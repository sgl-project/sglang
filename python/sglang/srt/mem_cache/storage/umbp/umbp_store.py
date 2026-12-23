"""UMBPStore — HiCache L3 storage backend using UMBP (local DRAM + SSD).

Follows the same pattern as MooncakeStore:
- Zero-copy v1 interface (batch_get_v1 / batch_set_v1)
- Uses mem_pool_host.get_page_buffer_meta() for pointer/size extraction
- Key suffix generation per TP rank / PP rank
"""

import hashlib
import logging
import os
import socket
import threading
from typing import Any, List, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.pool_host import HostKVCache

logger = logging.getLogger(__name__)


def _import_umbp_client():
    """Import UMBPClient from mori.umbp (requires mori built with BUILD_UMBP=ON)."""
    import mori.umbp as umbp_mod

    UMBPClient = umbp_mod.UMBPClient
    UMBPConfig = umbp_mod.UMBPConfig
    UMBPRole = umbp_mod.UMBPRole
    UMBPIoBackend = getattr(umbp_mod, "UMBPIoBackend", None)
    UMBPDurabilityMode = getattr(umbp_mod, "UMBPDurabilityMode", None)
    UMBPDistributedConfig = getattr(umbp_mod, "UMBPDistributedConfig", None)
    UMBPStandaloneProcessConfig = getattr(umbp_mod, "UMBPStandaloneProcessConfig", None)
    UMBPDeploymentMode = getattr(umbp_mod, "UMBPDeploymentMode", None)

    return (
        UMBPClient,
        UMBPConfig,
        UMBPRole,
        UMBPIoBackend,
        UMBPDurabilityMode,
        UMBPDistributedConfig,
        UMBPStandaloneProcessConfig,
        UMBPDeploymentMode,
    )


def _optional_env_int(name: str) -> Optional[int]:
    value = os.getenv(name)
    return int(value) if value is not None else None


def _optional_env_str(name: str) -> Optional[str]:
    value = os.getenv(name)
    return value if value is not None and value != "" else None


_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})


def _strict_bool(value: Any, key: str) -> bool:
    """Strict boolean parse; raises rather than silently inverting (bool("false") is True)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
    elif isinstance(value, str):
        norm = value.strip().lower()
        if norm in _TRUE_STRINGS:
            return True
        if norm in _FALSE_STRINGS:
            return False
    raise ValueError(
        f"extra_config[{key!r}] must be a boolean-like value "
        f"(true/false, 1/0, yes/no, on/off), got {value!r}"
    )


def _cast_like(current: Any, value: Any, key: str) -> Any:
    """Cast ``value`` to match the type of an existing config attribute."""
    if isinstance(current, bool):
        return _strict_bool(value, key)
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return str(value)


def _default_node_address() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "127.0.0.1"


def _select_rank_config_value(
    value: Any,
    rank_index: int,
    field_name: str,
    cast_type,
    auto_increment_scalar: bool = False,
):
    if value is None:
        raise ValueError(f"{field_name} must not be None")

    candidates = value
    if isinstance(value, str) and "," in value:
        candidates = [item.strip() for item in value.split(",") if item.strip()]

    if isinstance(candidates, (list, tuple)):
        if not candidates:
            raise ValueError(f"{field_name} must not be empty")
        if rank_index >= len(candidates):
            raise ValueError(
                f"{field_name} has {len(candidates)} entries, but rank_index={rank_index}"
            )
        return cast_type(candidates[rank_index])

    selected = cast_type(candidates)
    if auto_increment_scalar:
        selected = cast_type(selected + rank_index)
    return selected


# extra_config is an explicit allow-list grouped by the scope in which each key
# takes effect (distributed mode is enabled by master_address). Advanced SPDK
# knobs outside this list go through the "spdk_passthrough" escape hatch.
_COMMON_EXTRA_KEYS = frozenset(
    {
        "node_address",
        "node_id",
        "node_tags",
        "tags",
        "dram_capacity_bytes",
        "ssd_enabled",
        "ssd_storage_dir",
        "ssd_capacity_bytes",
        "ssd_segment_size_bytes",
        "ssd_queue_depth",
        "ssd_io_backend",
        "ssd_durability_mode",
        "ssd_backend",
        "ssd_high_watermark",
        "ssd_low_watermark",
        "ssd_copy_queue_depth",
        "ssd_copy_worker_threads",
        "spdk_nvme_pci_addr",
        "spdk_proxy_shm_name",
        "spdk_proxy_startup_timeout_ms",
        "spdk_proxy_bin",
        "spdk_proxy_tenant_id",
        "spdk_proxy_tenant_id_base",
        "spdk_proxy_tenant_quota_bytes",
        "spdk_proxy_max_channels",
        "spdk_proxy_data_per_channel_mb",
        "spdk_proxy_auto_start",
        "spdk_proxy_idle_exit_timeout_ms",
        "spdk_proxy_allow_borrow",
        "spdk_proxy_reserved_shared_bytes",
        "spdk_passthrough",
        "kv_events_subscriber",
        "kv_events_endpoint",
        "kv_events_topic",
        "disable_zero_copy_register",
        "extra_backend_tag",
    }
)

# No-op in distributed mode (PeerSsdManager/SsdCopyPipeline have no equivalent).
_STANDALONE_ONLY_EXTRA_KEYS = frozenset(
    {
        "ssd_copy_async",
        "ssd_copy_batch_max_ops",
        "eviction_policy",
        "eviction_candidate_window",
        "auto_promote_on_read",
        "standalone_address",
        "standalone_auto_start",
        "standalone_startup_timeout_ms",
    }
)

_DISTRIBUTED_ONLY_EXTRA_KEYS = frozenset(
    {
        "master_address",
        "auto_heartbeat",
        "io_engine_host",
        "io_engine_port",
        "staging_buffer_size",
        "ranged_scratch_size",
        "ssd_staging_buffer_size",
        "ssd_staging_buffer_slots",
        "peer_service_port",
        "cache_remote_fetches",
        "dram_page_size",
    }
)

_KNOWN_EXTRA_KEYS = (
    _COMMON_EXTRA_KEYS | _STANDALONE_ONLY_EXTRA_KEYS | _DISTRIBUTED_ONLY_EXTRA_KEYS
)


def _warn_extra_config_scope(extra: dict, distributed_enabled: bool) -> None:
    """Warn about unknown keys and keys set in a mode where they are no-op."""
    for key in extra:
        if key not in _KNOWN_EXTRA_KEYS:
            logger.warning(
                "UMBPStore: unknown extra_config key %r is ignored. Check for a "
                "typo; advanced SPDK knobs go through extra_config['spdk_passthrough'].",
                key,
            )
    if distributed_enabled:
        for key in _STANDALONE_ONLY_EXTRA_KEYS:
            if key in extra:
                logger.warning(
                    "UMBPStore: extra_config[%r] is a standalone-only knob and has "
                    "no effect in distributed mode (master_address set).",
                    key,
                )
    else:
        for key in _DISTRIBUTED_ONLY_EXTRA_KEYS:
            if key in extra and key != "master_address":
                logger.warning(
                    "UMBPStore: extra_config[%r] only applies in distributed mode "
                    "(master_address) and is ignored in standalone/local mode.",
                    key,
                )


# Stands in for a real page hash when sizing the SPDK key guard. Page keys are
# SHA-256 hex, the same width as get_hash_str (cpp_utils/hash_binding.cpp,
# kHexLen). If the page hash changes, update this and the guard together.
_PAGE_HASH_PLACEHOLDER = hashlib.sha256(b"").hexdigest()


class UMBPStore(HiCacheStorage):
    """Local DRAM+SSD storage backend for HiCache L3 caching.

    Compatible with the zero-copy v1 interface used by CacheController.
    """

    # MoRI's SPDK proxy clamps keys to kMaxKeyLen - 1 = 255 bytes.
    _SPDK_MAX_KEY_BYTES = 255
    _spdk_key_check = False

    def __init__(
        self,
        storage_config: HiCacheStorageConfig = None,
        mem_pool_host: HostKVCache = None,
        *,
        per_rank_keyspace: bool = False,
    ):
        # per_rank_keyspace: the direct linker already organises keys by its own
        # cache-group rank, so HiCache's shared-SSD leader/follower deduplication
        # must not be layered on top. Default False preserves the existing
        # HiCache L3 behaviour.
        (
            UMBPClient,
            UMBPConfig,
            UMBPRole,
            UMBPIoBackend,
            UMBPDurabilityMode,
            UMBPDistributedConfig,
            UMBPStandaloneProcessConfig,
            UMBPDeploymentMode,
        ) = _import_umbp_client()

        if storage_config is not None:
            self.is_mla_backend = storage_config.is_mla_model
            self.is_rank_replicated = storage_config.is_rank_replicated
            self.local_rank = storage_config.tp_rank
            self.pp_rank = storage_config.pp_rank
            self.pp_size = storage_config.pp_size
            self.tp_size = storage_config.tp_size
        else:
            self.is_mla_backend = False
            self.is_rank_replicated = False
            self.local_rank = 0
            self.pp_rank = 0
            self.pp_size = 1
            self.tp_size = 1
        self._umbp_deployment_mode_enum = UMBPDeploymentMode

        cfg = UMBPConfig.from_environment()
        # UMBPStore owns role selection explicitly. Do not inherit LOCAL_RANK /
        # UMBP_ROLE-based multi-process defaults from mori here, otherwise
        # ordinary multi-rank sglang runs can accidentally become follower-only
        # and skip writes.
        cfg.role = UMBPRole.Standalone
        extra = getattr(storage_config, "extra_config", None) or {}
        prefix_parts = []
        if extra.get("extra_backend_tag") is not None:
            prefix_parts.append(str(extra["extra_backend_tag"]))
        if storage_config is not None and storage_config.model_name:
            prefix_parts.append("-".join(storage_config.model_name.split("/")))
        self.config_prefix = "_".join(prefix_parts) if prefix_parts else None
        explicit_tenant_id = (
            os.getenv("UMBP_SPDK_PROXY_TENANT_ID") is not None
            or "spdk_proxy_tenant_id" in extra
        )
        tenant_id_base = (
            int(extra["spdk_proxy_tenant_id_base"])
            if "spdk_proxy_tenant_id_base" in extra
            else _optional_env_int("UMBP_SPDK_PROXY_TENANT_ID_BASE")
        )
        dp_rank_hint = _optional_env_int("SGLANG_DP_RANK")
        dp_size_hint = _optional_env_int("SGLANG_DP_SIZE")
        local_rank_hint = _optional_env_int("LOCAL_RANK")

        if dp_rank_hint is None:
            try:
                from sglang.srt.layers.dp_attention import (
                    is_dp_attention_enabled,
                )
                from sglang.srt.runtime_context import get_parallel

                if is_dp_attention_enabled():
                    dp_rank_hint = get_parallel().attn_dp_rank
                    dp_size_hint = get_parallel().attn_dp_size
            except (ImportError, AssertionError, RuntimeError):
                pass

        if local_rank_hint is not None:
            unique_rank = local_rank_hint
        else:
            base_rank = dp_rank_hint if dp_rank_hint is not None else 0
            unique_rank = ((base_rank * max(self.pp_size, 1)) + self.pp_rank) * max(
                self.tp_size, 1
            ) + self.local_rank

        # Load settings from extra_config if available
        if "dram_capacity_bytes" in extra:
            cfg.dram.capacity_bytes = int(extra["dram_capacity_bytes"])
        if "ssd_enabled" in extra:
            cfg.ssd.enabled = _strict_bool(extra["ssd_enabled"], "ssd_enabled")
        if "ssd_storage_dir" in extra:
            cfg.ssd.storage_dir = str(extra["ssd_storage_dir"])
        if "ssd_capacity_bytes" in extra:
            cfg.ssd.capacity_bytes = int(extra["ssd_capacity_bytes"])
        if "ssd_copy_async" in extra:
            cfg.copy_pipeline.async_enabled = _strict_bool(
                extra["ssd_copy_async"], "ssd_copy_async"
            )
        if "ssd_copy_queue_depth" in extra:
            cfg.copy_pipeline.queue_depth = int(extra["ssd_copy_queue_depth"])
        if "ssd_segment_size_bytes" in extra:
            cfg.ssd.segment_size_bytes = int(extra["ssd_segment_size_bytes"])
        if "ssd_copy_batch_max_ops" in extra:
            cfg.copy_pipeline.batch_max_ops = int(extra["ssd_copy_batch_max_ops"])
        if "ssd_queue_depth" in extra:
            cfg.ssd.io.queue_depth = int(extra["ssd_queue_depth"])
        if "ssd_copy_worker_threads" in extra:
            cfg.copy_pipeline.worker_threads = int(extra["ssd_copy_worker_threads"])
        if "auto_promote_on_read" in extra:
            cfg.eviction.auto_promote_on_read = _strict_bool(
                extra["auto_promote_on_read"], "auto_promote_on_read"
            )
        if "eviction_policy" in extra:
            cfg.eviction.policy = str(extra["eviction_policy"])
        if "eviction_candidate_window" in extra:
            cfg.eviction.candidate_window = int(extra["eviction_candidate_window"])
        if "ssd_io_backend" in extra:
            backend = str(extra["ssd_io_backend"]).strip().lower()
            if backend not in ("posix", "io_uring"):
                raise ValueError(
                    "extra_config['ssd_io_backend'] must be one of: posix, io_uring"
                )
            if UMBPIoBackend is not None:
                cfg.ssd.io.backend = (
                    UMBPIoBackend.Posix if backend == "posix" else UMBPIoBackend.IoUring
                )
        if "ssd_durability_mode" in extra:
            # Validate even when the enum is unavailable (older mori / mocks).
            durability = str(extra["ssd_durability_mode"]).strip().lower()
            if durability not in ("strict", "sync", "relaxed", "async"):
                raise ValueError(
                    "extra_config['ssd_durability_mode'] must be one of: "
                    "strict, sync, relaxed, async"
                )
            if UMBPDurabilityMode is not None:
                if durability in ("strict", "sync"):
                    cfg.ssd.durability.mode = UMBPDurabilityMode.Strict
                else:
                    cfg.ssd.durability.mode = UMBPDurabilityMode.Relaxed
        if "ssd_backend" in extra:
            ssd_backend = str(extra["ssd_backend"]).strip().lower()
            if ssd_backend not in ("file", "spdk", "spdk_proxy"):
                raise ValueError(
                    "extra_config['ssd_backend'] must be one of: file, spdk, spdk_proxy"
                )
            cfg.ssd.ssd_backend = ssd_backend
        if "spdk_nvme_pci_addr" in extra:
            cfg.ssd.spdk_nvme_pci_addr = str(extra["spdk_nvme_pci_addr"])
        if "spdk_proxy_shm_name" in extra:
            cfg.ssd.spdk_proxy_shm_name = str(extra["spdk_proxy_shm_name"])
        if "spdk_proxy_startup_timeout_ms" in extra:
            cfg.ssd.spdk_proxy_startup_timeout_ms = int(
                extra["spdk_proxy_startup_timeout_ms"]
            )
        if "spdk_proxy_bin" in extra:
            cfg.ssd.spdk_proxy_bin = str(extra["spdk_proxy_bin"])
        if "spdk_proxy_tenant_id" in extra:
            cfg.ssd.spdk_proxy_tenant_id = int(extra["spdk_proxy_tenant_id"])
        if "spdk_proxy_tenant_quota_bytes" in extra:
            cfg.ssd.spdk_proxy_tenant_quota_bytes = int(
                extra["spdk_proxy_tenant_quota_bytes"]
            )
        if "spdk_proxy_max_channels" in extra:
            cfg.ssd.spdk_proxy_max_channels = int(extra["spdk_proxy_max_channels"])
        if "spdk_proxy_data_per_channel_mb" in extra:
            cfg.ssd.spdk_proxy_data_per_channel_mb = int(
                extra["spdk_proxy_data_per_channel_mb"]
            )
        if "spdk_proxy_auto_start" in extra:
            cfg.ssd.spdk_proxy_auto_start = _strict_bool(
                extra["spdk_proxy_auto_start"], "spdk_proxy_auto_start"
            )
        if "spdk_proxy_idle_exit_timeout_ms" in extra:
            cfg.ssd.spdk_proxy_idle_exit_timeout_ms = int(
                extra["spdk_proxy_idle_exit_timeout_ms"]
            )
        if "spdk_proxy_allow_borrow" in extra:
            cfg.ssd.spdk_proxy_allow_borrow = _strict_bool(
                extra["spdk_proxy_allow_borrow"], "spdk_proxy_allow_borrow"
            )
        if "spdk_proxy_reserved_shared_bytes" in extra:
            cfg.ssd.spdk_proxy_reserved_shared_bytes = int(
                extra["spdk_proxy_reserved_shared_bytes"]
            )

        # Expert escape hatch for advanced SPDK knobs outside the stable
        # extra_config surface, forwarded to UMBPSsdConfig as-is.
        if "spdk_passthrough" in extra:
            overrides = extra["spdk_passthrough"]
            if not isinstance(overrides, dict):
                raise ValueError(
                    "extra_config['spdk_passthrough'] must be a dict of "
                    "spdk_* field overrides"
                )
            applied = []
            for field_name, field_value in overrides.items():
                if not field_name.startswith("spdk_") or not hasattr(
                    cfg.ssd, field_name
                ):
                    raise ValueError(
                        f"spdk_passthrough: unknown SSD config field {field_name!r} "
                        "(must be an existing spdk_* field on UMBPSsdConfig)"
                    )
                current = getattr(cfg.ssd, field_name)
                setattr(
                    cfg.ssd,
                    field_name,
                    _cast_like(current, field_value, field_name),
                )
                applied.append(field_name)
            if applied:
                logger.warning(
                    "UMBPStore: using spdk_passthrough expert escape hatch for "
                    "fields %s; these are advanced backend knobs forwarded directly "
                    "to UMBPSsdConfig and are not part of the stable extra_config "
                    "surface.",
                    applied,
                )

        if "ssd_high_watermark" in extra and hasattr(cfg.ssd, "high_watermark"):
            cfg.ssd.high_watermark = float(extra["ssd_high_watermark"])
        if "ssd_low_watermark" in extra and hasattr(cfg.ssd, "low_watermark"):
            cfg.ssd.low_watermark = float(extra["ssd_low_watermark"])

        # Operator-controlled escape hatch for hosts whose RDMA NIC cannot
        # register a single memory region as large as the full host KV buffer
        # (e.g. AINIC has a per-MR size cap).  When set, skip the one-shot
        # register_memory() call in register_mem_pool_host() and stay on the
        # staging-buffer fallback path (each transfer copies through a
        # staging_buffer_size-bounded MR that the IO engine pre-registers).
        disable_zero_copy_register = extra.get(
            "disable_zero_copy_register",
            _optional_env_str("UMBP_DISABLE_ZERO_COPY_REGISTER"),
        )
        self._disable_zero_copy_register = (
            _strict_bool(disable_zero_copy_register, "disable_zero_copy_register")
            if disable_zero_copy_register is not None
            else False
        )

        master_address = extra.get(
            "master_address", _optional_env_str("UMBP_MASTER_ADDRESS")
        )
        standalone_extra_address = extra.get("standalone_address")
        standalone_env_address = _optional_env_str("UMBP_STANDALONE_ADDRESS")
        standalone_address = standalone_extra_address or standalone_env_address
        # Verify the client did not silently fall back to local mode.
        self._standalone_process_expected = bool(standalone_address)
        if master_address and standalone_address:
            raise ValueError(
                "master_address and standalone_address are mutually exclusive "
                "(distributed vs. standalone-process mode)."
            )
        if (
            mem_pool_host is not None
            and standalone_extra_address
            and not standalone_env_address
        ):
            raise ValueError(
                "standalone_address in hicache-storage-backend-extra-config is "
                "not supported when a host KV pool is present. The host memory "
                "pool allocator chooses Anonymous vs. AnonymousShm before "
                "extra_config is parsed, so set UMBP_STANDALONE_ADDRESS in the "
                "process environment instead."
            )

        # Both remote modes use the same worker identity.
        def _resolve_node_address() -> str:
            node_address = extra.get(
                "node_address", _optional_env_str("UMBP_NODE_ADDRESS")
            )
            if node_address is None:
                return _default_node_address()
            return _select_rank_config_value(
                node_address, unique_rank, "node_address", str
            )

        def _resolve_node_id(node_address: str) -> str:
            node_id = extra.get("node_id", _optional_env_str("UMBP_NODE_ID"))
            if node_id is None:
                return (
                    f"{node_address}:dp{dp_rank_hint if dp_rank_hint is not None else 0}"
                    f":pp{self.pp_rank}:tp{self.local_rank}"
                )
            return _select_rank_config_value(node_id, unique_rank, "node_id", str)

        def _resolve_node_tags() -> List[str]:
            raw_tags = extra.get("node_tags", extra.get("tags"))
            if raw_tags is None:
                raw_tags = _optional_env_str("UMBP_NODE_TAGS")
            if raw_tags is None:
                return []
            if isinstance(raw_tags, str):
                return [tag.strip() for tag in raw_tags.split(",") if tag.strip()]
            return [str(tag) for tag in raw_tags]

        _warn_extra_config_scope(extra, distributed_enabled=bool(master_address))
        if master_address and UMBPDistributedConfig is not None:
            dist_cfg = UMBPDistributedConfig()
            dist_cfg.master_config.master_address = str(master_address)

            if "ssd_copy_worker_threads" not in extra:
                cfg.copy_pipeline.worker_threads = 1

            node_address = _resolve_node_address()
            dist_cfg.master_config.node_address = node_address
            dist_cfg.master_config.node_id = _resolve_node_id(node_address)
            if hasattr(dist_cfg.master_config, "tags"):
                dist_cfg.master_config.tags = _resolve_node_tags()

            if "auto_heartbeat" in extra:
                dist_cfg.master_config.auto_heartbeat = _strict_bool(
                    extra["auto_heartbeat"], "auto_heartbeat"
                )

            io_engine_host = extra.get(
                "io_engine_host", _optional_env_str("UMBP_IO_ENGINE_HOST")
            )
            if io_engine_host is None:
                io_engine_host = node_address
            else:
                io_engine_host = _select_rank_config_value(
                    io_engine_host,
                    unique_rank,
                    "io_engine_host",
                    str,
                )
            dist_cfg.io_engine.host = io_engine_host

            io_engine_port = extra.get(
                "io_engine_port", _optional_env_str("UMBP_IO_ENGINE_PORT")
            )
            if io_engine_port is not None:
                dist_cfg.io_engine.port = _select_rank_config_value(
                    io_engine_port,
                    unique_rank,
                    "io_engine_port",
                    int,
                    auto_increment_scalar=True,
                )

            if "staging_buffer_size" in extra:
                dist_cfg.staging_buffer_size = int(extra["staging_buffer_size"])
            if "ranged_scratch_size" in extra and hasattr(
                dist_cfg, "ranged_scratch_size"
            ):
                dist_cfg.ranged_scratch_size = int(extra["ranged_scratch_size"])

            if "ssd_staging_buffer_size" in extra and hasattr(
                dist_cfg, "ssd_staging_buffer_size"
            ):
                dist_cfg.ssd_staging_buffer_size = int(extra["ssd_staging_buffer_size"])
            if "ssd_staging_buffer_slots" in extra and hasattr(
                dist_cfg, "ssd_staging_buffer_slots"
            ):
                dist_cfg.ssd_staging_buffer_slots = int(
                    extra["ssd_staging_buffer_slots"]
                )

            peer_service_port = extra.get(
                "peer_service_port", _optional_env_str("UMBP_PEER_SERVICE_PORT")
            )
            if peer_service_port is not None:
                dist_cfg.peer_service_port = _select_rank_config_value(
                    peer_service_port,
                    unique_rank,
                    "peer_service_port",
                    int,
                    auto_increment_scalar=True,
                )

            cache_remote_fetches = extra.get(
                "cache_remote_fetches",
                _optional_env_str("UMBP_CACHE_REMOTE_FETCHES"),
            )
            if cache_remote_fetches is not None:
                dist_cfg.cache_remote_fetches = _strict_bool(
                    cache_remote_fetches, "cache_remote_fetches"
                )

            # Auto-compute master's PageBitmapAllocator page_size so every
            # UMBPStore Put/Get maps to exactly one master page (no partial
            # tail, 1 RDMA per page).  Resolution order:
            #   1. extra_config["dram_page_size"] — explicit operator override
            #      (escape hatch for debugging / forced experiments).
            #   2. derived from mem_pool_host (the normal production path).
            #   3. left at 0 when neither source is available; mori's
            #      UMBPDistributedConfig.dram_page_size defaults to 0, which
            #      delegates to the master-side ClientRegistryConfig
            #      .default_dram_page_size (2 MiB by default). The
            #      partial-tail safety net in PoolClient handles any
            #      size mismatch.
            #
            # Logical-anchor host pools (the DeepSeek-V4 HiCache HostPoolGroup
            # whose KV anchor is a LogicalHostPool that owns only page indices
            # and no physical KV tensor) return None from get_page_buffer_meta()
            # by design — the real per-page byte sizes live in the v2 side pools
            # (SWA / compressed KV / indexer / state), which each carry their own
            # dimensions. There is no single page size that fits all of them, so
            # we leave dram_page_size at 0 and let the mori master use its
            # default with the PoolClient partial-tail safety net.
            page_byte_size = None
            if "dram_page_size" in extra:
                page_byte_size = int(extra["dram_page_size"])
            elif mem_pool_host is not None:
                split_factor = 1
                if (
                    not self.is_mla_backend
                    and storage_config is not None
                    and storage_config.should_split_heads
                ):
                    split_factor = storage_config.tp_lcm_size // storage_config.tp_size
                page_byte_size = mem_pool_host.get_page_buffer_element_size(
                    split_factor
                )

            if (
                page_byte_size is not None
                and page_byte_size > 0
                and hasattr(dist_cfg, "dram_page_size")
            ):
                dist_cfg.dram_page_size = int(page_byte_size)
                logger.info(
                    "UMBPStore: setting master dram_page_size=%d "
                    "(ksize_per_token=%s × page_size=%s%s)",
                    dist_cfg.dram_page_size,
                    (
                        mem_pool_host.get_ksize_per_token()
                        if mem_pool_host is not None
                        else "n/a"
                    ),
                    (mem_pool_host.page_size if mem_pool_host is not None else "n/a"),
                    (
                        f" / split_factor={storage_config.tp_lcm_size // storage_config.tp_size}"
                        if (
                            mem_pool_host is not None
                            and storage_config is not None
                            and storage_config.should_split_heads
                        )
                        else ""
                    ),
                )

            cfg.distributed = dist_cfg
            logger.info(
                "UMBPStore distributed mode: master=%s, node_id=%s, node_addr=%s, "
                "io=%s:%s, peer_port=%s",
                dist_cfg.master_config.master_address,
                dist_cfg.master_config.node_id,
                dist_cfg.master_config.node_address,
                dist_cfg.io_engine.host,
                dist_cfg.io_engine.port,
                dist_cfg.peer_service_port,
            )
        elif standalone_address:
            if UMBPStandaloneProcessConfig is None:
                raise RuntimeError(
                    "Installed mori does not expose UMBPStandaloneProcessConfig"
                )
            standalone_cfg = UMBPStandaloneProcessConfig()
            standalone_cfg.address = str(standalone_address)
            auto_start = extra.get(
                "standalone_auto_start",
                _optional_env_str("UMBP_STANDALONE_AUTO_START"),
            )
            if auto_start is not None:
                standalone_cfg.auto_start = _strict_bool(
                    auto_start, "standalone_auto_start"
                )
            startup_timeout_ms = extra.get(
                "standalone_startup_timeout_ms",
                _optional_env_int("UMBP_STANDALONE_STARTUP_TIMEOUT_MS"),
            )
            if startup_timeout_ms is not None:
                standalone_cfg.startup_timeout_ms = int(startup_timeout_ms)
            if standalone_cfg.startup_timeout_ms <= 0:
                raise ValueError("standalone_startup_timeout_ms must be > 0")
            if all(
                hasattr(standalone_cfg, field)
                for field in ("worker_node_address", "worker_node_id", "tags")
            ):
                worker_node_address = _resolve_node_address()
                standalone_cfg.worker_node_address = worker_node_address
                standalone_cfg.worker_node_id = _resolve_node_id(worker_node_address)
                standalone_cfg.tags = _resolve_node_tags()
            else:
                logger.warning(
                    "UMBPStore standalone-process mode: installed mori does not "
                    "expose worker identity on UMBPStandaloneProcessConfig; a "
                    "distributed-backed standalone server cannot build per-worker "
                    "external-KV identities."
                )
            cfg.standalone_process = standalone_cfg
            logger.info(
                "UMBPStore standalone-process mode: address=%s, auto_start=%s, "
                "startup_timeout_ms=%s",
                standalone_cfg.address,
                standalone_cfg.auto_start,
                standalone_cfg.startup_timeout_ms,
            )

        self.storage_config = storage_config

        # MLA + TP > 1: shared SSD mode (standalone only).
        # In distributed mode every rank is a peer of the master-led pool; we
        # must NOT short-circuit followers (would leave their DRAM pool empty
        # while the master still routes keys to them, causing Get misses).
        self.is_mla_follower = False
        tp_size = self.tp_size
        use_spdk = cfg.ssd.ssd_backend in ("spdk", "spdk_proxy")
        remote_process_enabled = (
            cfg.distributed is not None or cfg.standalone_process is not None
        )
        # Shared SSD exists to deduplicate MLA KV, which TP replicates: one
        # rank owns the bytes and the others read them back. A caller that
        # already keys per rank has nothing to deduplicate -- and would be
        # broken by the scheme, because a follower would be sent looking for
        # keys the leader never wrote under the follower's own suffix.
        #
        # It is also the reason embedded mode could not run: followers are the
        # one role whose client reports no ranged multi-buffer I/O, which
        # page-granular objects require. Standalone never hit this, not by
        # design but because remote_process_enabled short-circuits it there.
        if (
            not remote_process_enabled
            and not per_rank_keyspace
            and self.is_rank_replicated
            and tp_size > 1
        ):
            cfg.ssd.enabled = True
            if self.local_rank == 0:
                # Leader: copy every DRAM write to shared SSD.
                cfg.role = UMBPRole.SharedSSDLeader
            else:
                # Follower: read-only access.
                cfg.role = UMBPRole.SharedSSDFollower
                self.is_mla_follower = True
                # SPDK: follower must use the proxy path rather than direct
                # SpdkSsdTier.  Give a longer startup timeout so followers can
                # wait for the shared proxy service to become READY.
                if use_spdk:
                    cfg.ssd.ssd_backend = "spdk_proxy"
                    if cfg.ssd.spdk_proxy_startup_timeout_ms < 60000:
                        cfg.ssd.spdk_proxy_startup_timeout_ms = 60000
            logger.info(
                "UMBPStore MLA+TP>1: rank=%d, role=%s, ssd_backend=%s, shared_ssd=%s",
                self.local_rank,
                "leader" if self.local_rank == 0 else "follower",
                cfg.ssd.ssd_backend,
                cfg.ssd.storage_dir,
            )

        try:
            from sglang.srt.layers.dp_attention import (
                is_dp_attention_enabled,
            )
            from sglang.srt.runtime_context import get_parallel

            if is_dp_attention_enabled():
                dp_rank = get_parallel().attn_dp_rank
                dp_size = get_parallel().attn_dp_size
                dp_rank_hint = dp_rank
                dp_size_hint = dp_size
                if cfg.ssd.enabled:
                    if cfg.ssd.ssd_backend in ("spdk", "spdk_proxy"):
                        # DP + SPDK must always use the proxy service path.
                        # Direct SpdkSsdTier is single-process and cannot
                        # provide tenant isolation across DP ranks.
                        cfg.ssd.ssd_backend = "spdk_proxy"
                        if cfg.ssd.spdk_proxy_startup_timeout_ms < 60000:
                            cfg.ssd.spdk_proxy_startup_timeout_ms = 60000
                        if tenant_id_base is not None:
                            cfg.ssd.spdk_proxy_tenant_id = tenant_id_base + dp_rank
                        elif not explicit_tenant_id:
                            cfg.ssd.spdk_proxy_tenant_id = dp_rank
                        elif dp_size > 1:
                            logger.warning(
                                "UMBPStore DP isolation: using explicit fixed tenant_id=%s "
                                "with dp_size=%d; all DP groups will share one tenant "
                                "unless you set spdk_proxy_tenant_id_base",
                                cfg.ssd.spdk_proxy_tenant_id,
                                dp_size,
                            )
                        if cfg.ssd.spdk_proxy_tenant_quota_bytes <= 0 and dp_size > 1:
                            # Reserve 5% headroom for offset allocator bin
                            # rounding (small-float bins round up each
                            # allocation by up to ~12.5%).
                            safe_cap = int(cfg.ssd.capacity_bytes * 0.95)
                            cfg.ssd.spdk_proxy_tenant_quota_bytes = max(
                                1, safe_cap // dp_size
                            )
                        # Validate: total tenant quotas must fit within SSD
                        # capacity after allocator rounding.
                        if dp_size > 1:
                            total_quota = (
                                cfg.ssd.spdk_proxy_tenant_quota_bytes * dp_size
                            )
                            if total_quota > cfg.ssd.capacity_bytes:
                                old_quota = cfg.ssd.spdk_proxy_tenant_quota_bytes
                                safe_cap = int(cfg.ssd.capacity_bytes * 0.95)
                                cfg.ssd.spdk_proxy_tenant_quota_bytes = max(
                                    1, safe_cap // dp_size
                                )
                                logger.warning(
                                    "UMBPStore: tenant_quota_bytes=%d × dp_size=%d = %d "
                                    "exceeds ssd_capacity=%d. Reduced to %d to "
                                    "avoid SPDK proxy NO_SPACE. Consider "
                                    "increasing UMBP_SSD_BYTES.",
                                    old_quota,
                                    dp_size,
                                    total_quota,
                                    cfg.ssd.capacity_bytes,
                                    cfg.ssd.spdk_proxy_tenant_quota_bytes,
                                )
                        logger.info(
                            "UMBPStore DP isolation: dp_rank=%d, dp_size=%d, tenant_id=%s, tenant_quota_bytes=%s",
                            dp_rank,
                            dp_size,
                            getattr(cfg.ssd, "spdk_proxy_tenant_id", "n/a"),
                            getattr(cfg.ssd, "spdk_proxy_tenant_quota_bytes", "n/a"),
                        )
                    else:
                        cfg.ssd.storage_dir = f"{cfg.ssd.storage_dir}/dp{dp_rank}"
                        logger.info(
                            "UMBPStore DP isolation: dp_rank=%d, dp_size=%d, ssd_dir=%s",
                            dp_rank,
                            dp_size,
                            cfg.ssd.storage_dir,
                        )
        except (ImportError, AssertionError, RuntimeError):
            pass

        if (
            cfg.ssd.enabled
            and not self.is_mla_follower
            and not (self.is_rank_replicated and tp_size > 1)
            and cfg.ssd.ssd_backend not in ("spdk", "spdk_proxy")
        ):
            rank_dir_parts = []
            if dp_rank_hint is not None:
                rank_dir_parts.append(f"dp{dp_rank_hint}")
            if self.pp_size > 1:
                rank_dir_parts.append(f"pp{self.pp_rank}")
            if self.tp_size > 1:
                rank_dir_parts.append(f"tp{self.local_rank}")
            if not rank_dir_parts and unique_rank != 0:
                rank_dir_parts.append(f"rank{unique_rank}")
            if rank_dir_parts:
                cfg.ssd.storage_dir = os.path.join(
                    cfg.ssd.storage_dir, "_".join(rank_dir_parts)
                )
                logger.info(
                    "UMBPStore local SSD isolation: unique_rank=%d, ssd_dir=%s",
                    unique_rank,
                    cfg.ssd.storage_dir,
                )

        if cfg.ssd.enabled and cfg.ssd.ssd_backend in ("spdk", "spdk_proxy"):
            if dp_rank_hint is not None and tenant_id_base is not None:
                cfg.ssd.spdk_proxy_tenant_id = tenant_id_base + dp_rank_hint
            elif dp_rank_hint is not None and not explicit_tenant_id:
                cfg.ssd.spdk_proxy_tenant_id = dp_rank_hint
            if (
                dp_rank_hint is not None
                and dp_size_hint is not None
                and cfg.ssd.spdk_proxy_tenant_quota_bytes <= 0
                and dp_size_hint > 1
            ):
                safe_cap = int(cfg.ssd.capacity_bytes * 0.95)
                cfg.ssd.spdk_proxy_tenant_quota_bytes = max(1, safe_cap // dp_size_hint)

        # Initialize before the optional constructor-time pool registration.
        self.registered_pools: dict = {}
        self._kv_anchor_is_logical = (
            mem_pool_host is not None and mem_pool_host.kv_buffer is None
        )
        self._kv_anchor_is_page_envelope = bool(
            mem_pool_host is not None and mem_pool_host.stores_page_envelope
        )
        self._registered_regions: set = set()

        self.enable_pp = self.pp_size > 1
        if self.enable_pp:
            self.mha_suffix = f"{self.local_rank}_{self.pp_rank}"
            self.kv_rank_suffix = f"{self.pp_rank}"
        else:
            self.mha_suffix = f"{self.local_rank}"
            self.kv_rank_suffix = ""

        if not self.is_rank_replicated:
            self.kv_rank_suffix = self.mha_suffix

        self.split_factor = 0
        if storage_config and storage_config.should_split_heads:
            self.split_factor = storage_config.tp_lcm_size // storage_config.tp_size
            base_rank = self.local_rank * self.split_factor
            target_ranks = [base_rank + i for i in range(self.split_factor)]
            if self.enable_pp:
                self.mha_suffix = [f"{rank}_{self.pp_rank}" for rank in target_ranks]
            else:
                self.mha_suffix = [f"{rank}" for rank in target_ranks]

        logger.info(
            "UMBPStore initialized: dram=%d MB, ssd=%s, mla=%s, rank=%d, ssd_backend=%s",
            cfg.dram.capacity_bytes // (1024 * 1024),
            cfg.ssd.enabled,
            self.is_mla_backend,
            self.local_rank,
            cfg.ssd.ssd_backend,
        )

        # Only enforce the SPDK key limit for standalone auto-start. Embedded mode
        # receives the SSD config but serves DRAM only. An external standalone server
        # reads its own env, so this config never reaches it.
        sp = cfg.standalone_process
        self._spdk_key_check = (
            cfg.ssd.enabled
            and cfg.ssd.ssd_backend in ("spdk", "spdk_proxy")
            and sp is not None
            and sp.auto_start
        )
        if self._spdk_key_check and not self._kv_anchor_is_logical:
            keys, _ = self._anchor_keys([_PAGE_HASH_PLACEHOLDER])
            self._check_spdk_key_budget(keys, "anchor")

        # Build the client only after the key check, so a failed check does not
        # leave a standalone server started by UMBPClient running.
        self.client = UMBPClient(cfg)
        if mem_pool_host is not None:
            self.register_mem_pool_host(mem_pool_host)

        # ------------------------------------------------------------------
        # Optional KV events subscriber
        # Enabled via extra_config["kv_events_subscriber"] = True/1/"true".
        # Extra knobs:
        #   kv_events_endpoint — ZMQ connect address (default "tcp://localhost:5557")
        #   kv_events_topic    — topic filter matching the server's topic (default "")
        # ------------------------------------------------------------------
        _is_dp_mode = (
            dp_rank_hint is not None and dp_size_hint is not None and dp_size_hint > 1
        )
        _dp_rank = dp_rank_hint if dp_rank_hint is not None else 0

        self._kv_events_subscriber: Optional[KVEventsSubscriber] = None
        if _strict_bool(
            extra.get("kv_events_subscriber", False), "kv_events_subscriber"
        ):
            # DP mode: all DP clients subscribe (filter by dp_rank in on_event).
            # TP-only mode: only rank 0 subscribes.
            if _is_dp_mode or self.local_rank == 0:
                from sglang.srt.disaggregation.kv_events import ZmqEventPublisher

                kv_endpoint_base = str(
                    extra.get("kv_events_endpoint", "tcp://localhost:5557")
                )
                kv_endpoint = (
                    ZmqEventPublisher.offset_endpoint_port(kv_endpoint_base, _dp_rank)
                    if _is_dp_mode
                    else kv_endpoint_base
                )
                kv_topic = str(extra.get("kv_events_topic", ""))
                self._kv_events_subscriber = KVEventsSubscriber(
                    umbp_client=self.client,
                    endpoint=kv_endpoint,
                    topic=kv_topic,
                    dp_rank=_dp_rank if _is_dp_mode else None,
                )
                self._kv_events_subscriber.start()

    # ------------------------------------------------------------------
    # Host memory pool registration
    # ------------------------------------------------------------------
    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        super().register_mem_pool_host(mem_pool_host)
        assert self.mem_pool_host.layout in [
            "page_first",
            "page_first_direct",
            "page_head",
        ], "UMBP store only supports page_first, page_first_direct, or page_head layout"

        # A logical anchor owns indices; side pools carry the data.
        self._kv_anchor_is_logical = self.mem_pool_host.kv_buffer is None
        self._kv_anchor_is_page_envelope = self.mem_pool_host.stores_page_envelope
        self._zero_copy_registered = False

        # Side-pool registration needs the mode even for a logical anchor.
        self._is_standalone_process = False
        if self.client is not None:
            deployment_mode = None
            mode_enum = self._umbp_deployment_mode_enum
            try:
                deployment_mode = self.client.get_deployment_mode()
                if mode_enum is not None:
                    self._is_standalone_process = (
                        deployment_mode == mode_enum.StandaloneProcess
                    )
            except Exception as exc:
                if self._standalone_process_expected:
                    raise RuntimeError(
                        "UMBPStore expected standalone-process mode from "
                        "UMBP_STANDALONE_ADDRESS, but get_deployment_mode() failed."
                    ) from exc
            if self._standalone_process_expected:
                if mode_enum is None:
                    raise RuntimeError(
                        "UMBPStore expected standalone-process mode, but "
                        "UMBPDeploymentMode is not exposed by mori.umbp."
                    )
                if deployment_mode != mode_enum.StandaloneProcess:
                    raise RuntimeError(
                        "UMBPStore expected standalone-process mode, but the "
                        f"UMBP client reported deployment_mode={deployment_mode!r}."
                    )

        if self._kv_anchor_is_logical:
            return

        self._zero_copy_registered = self._register_host_buffer_for_zero_copy(
            mem_pool_host
        )

    @staticmethod
    def _pool_physical_buffers(host_pool: HostKVCache) -> List[Any]:
        """Return every non-empty physical tensor exposed by a host pool."""
        getter = getattr(host_pool, "get_hybrid_pool_buffer", None)
        buffers = getter() if getter is not None else None
        if not buffers:
            buffers = [getattr(host_pool, "kv_buffer", None)]
        flat: List[Any] = []
        for buffer in buffers:
            if buffer is None:
                continue
            for tensor in buffer if isinstance(buffer, (list, tuple)) else [buffer]:
                # Empty views may share storage; register_memory rejects zero bytes.
                if tensor is not None and tensor.numel() > 0:
                    flat.append(tensor)
        return flat

    @staticmethod
    def _buffer_extent(buffer, allocator) -> tuple:
        """Registerable (base pointer, size) of the allocation behind a tensor."""
        storage = buffer.untyped_storage()
        base = int(storage.data_ptr())
        size = int(storage.nbytes())
        # Hugepage-backed mmaps are rounded up to the hugepage boundary, and
        # ibv_reg_mr on AINIC / ROCm needs whole hugepages covered.
        mapped_size_fn = getattr(allocator, "mapped_size_for", None)
        mapped_size = (
            mapped_size_fn(base)
            if mapped_size_fn is not None
            else getattr(allocator, "mapped_size", 0)
        )
        return base, max(size, int(mapped_size or 0))

    def _register_host_buffer_for_zero_copy(self, host_pool: HostKVCache) -> bool:
        """Register host buffers; standalone failures are fatal without fallback."""
        if self.client is None:
            return False
        is_standalone_process = getattr(self, "_is_standalone_process", False)
        try:
            is_distributed = bool(self.client.is_distributed())
        except Exception:
            is_distributed = False
        if not (is_distributed or is_standalone_process):
            return False
        if not hasattr(self.client, "register_memory"):
            return False
        if getattr(self, "_disable_zero_copy_register", False):
            if is_standalone_process:
                raise RuntimeError(
                    "disable_zero_copy_register is not supported in UMBP "
                    "standalone-process mode: there is no staging-buffer "
                    "fallback path."
                )
            logger.info(
                "UMBPStore: skipping host KV buffer RDMA registration because "
                "disable_zero_copy_register=true (UMBP_DISABLE_ZERO_COPY_REGISTER). "
                "Falling back to the staging-buffer transfer path; per-transfer "
                "size is capped by distributed.staging_buffer_size."
            )
            return False
        buffers = self._pool_physical_buffers(host_pool)
        if not buffers:
            if is_standalone_process:
                raise RuntimeError(
                    f"UMBPStore: {type(host_pool).__name__} exposes no host buffer "
                    "to register; standalone-process mode has no fallback path."
                )
            return False

        mode = "standalone-process" if is_standalone_process else "distributed"
        allocator = getattr(host_pool, "allocator", None)
        # Already registered storage counts as covered.
        covered = 0
        for buffer in buffers:
            try:
                host_ptr, host_size = self._buffer_extent(buffer, allocator)
                if host_ptr in self._registered_regions:
                    covered += 1
                    continue
                ok = bool(self.client.register_memory(host_ptr, host_size))
            except Exception as exc:
                if is_standalone_process:
                    raise RuntimeError(
                        "UMBPStore: register_memory failed in standalone-process "
                        f"mode and cannot fall back: {exc}"
                    ) from exc
                logger.warning(
                    "UMBPStore: register_memory failed (%s); falling back to staging "
                    "buffer path. Per-transfer size will be capped by "
                    "distributed.staging_buffer_size.",
                    exc,
                )
                return False
            if not ok:
                if is_standalone_process:
                    raise RuntimeError(
                        "UMBPStore: register_memory returned false in "
                        "standalone-process mode; no fallback path exists."
                    )
                logger.warning(
                    "UMBPStore: register_memory returned false; staying on staging "
                    "buffer fallback path."
                )
                return False
            self._registered_regions.add(host_ptr)
            covered += 1
            logger.info(
                "UMBPStore: registered host buffer for zero-copy "
                "(ptr=0x%x, size=%d MB, mode=%s)",
                host_ptr,
                host_size // (1024 * 1024),
                mode,
            )
        return covered == len(buffers)

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        if host_pool_name == PoolName.KV:
            return
        if self._spdk_key_check:
            self._check_hybrid_pool_budget(host_pool, host_pool_name)
        self.registered_pools[host_pool_name] = host_pool
        self._register_host_buffer_for_zero_copy(host_pool)

    def _check_hybrid_pool_budget(self, host_pool, pool_name):
        keys, _ = self._get_hybrid_page_component_keys(
            [_PAGE_HASH_PLACEHOLDER], PoolTransfer(name=pool_name), host_pool=host_pool
        )
        if not keys:
            return
        self._check_spdk_key_budget(keys, f"hybrid pool {pool_name}")

    # ------------------------------------------------------------------
    # Key suffix generation — mirrors MooncakeStore
    # ------------------------------------------------------------------
    def _check_spdk_key_budget(self, keys, kind: str) -> None:
        if not keys:
            return
        longest = max(len(key.encode("utf-8")) for key in keys)
        if longest > self._SPDK_MAX_KEY_BYTES:
            prefix_bytes = len((self.config_prefix or "").encode("utf-8"))
            raise ValueError(
                f"UMBP SPDK store: longest {kind} key is {longest} UTF-8 bytes, "
                f"over the SPDK key limit of {self._SPDK_MAX_KEY_BYTES}. "
                f"The namespace prefix is {prefix_bytes} bytes; "
                "shorten the served model name or extra_backend_tag."
            )

    def _anchor_key_suffixes(self) -> tuple[str, ...]:
        if self._kv_anchor_is_page_envelope:
            # Object format does not determine whether TP ranks share its bytes.
            return (f"_{self.kv_rank_suffix}_kv",)
        if self.is_mla_backend:
            return (f"_{self.kv_rank_suffix}_k",)
        ranks = (
            self.mha_suffix
            if self.storage_config and self.storage_config.should_split_heads
            else (self.mha_suffix,)
        )
        return tuple(
            f"_{rank}_{component}" for rank in ranks for component in ("k", "v")
        )

    def _namespace_key(self, key: str) -> str:
        """Apply the served-model prefix. Every anchor and hybrid key goes through here."""
        return f"{self.config_prefix}_{key}" if self.config_prefix else key

    def _anchor_keys(self, keys) -> tuple[list[str], int]:
        suffixes = self._anchor_key_suffixes()
        key_list = [
            self._namespace_key(f"{key}{suffix}") for key in keys for suffix in suffixes
        ]
        return key_list, len(suffixes)

    def _batch_preprocess(self, keys, host_indices):
        assert len(keys) > 0
        assert len(keys) == len(host_indices) // self.mem_pool_host.page_size
        key_list, _ = self._anchor_keys(keys)
        if (
            not self._kv_anchor_is_page_envelope
            and not self.is_mla_backend
            and self.storage_config
            and self.storage_config.should_split_heads
        ):
            ptr_list, element_size_list = (
                self.mem_pool_host.get_split_heads_page_buffer_meta(
                    host_indices, self.split_factor
                )
            )
        else:
            ptr_list, element_size_list = self.mem_pool_host.get_page_buffer_meta(
                host_indices
            )
        assert len(key_list) == len(ptr_list)
        return key_list, ptr_list, element_size_list

    def _batch_postprocess(self, results: List[bool], is_set_operate=False):
        """Convert per-key-component results to per-page results.

        Unified page envelopes and MLA have one object per page. Ordinary MHA
        has K+V pairs, or one pair per split rank.
        """
        group_size = len(self._anchor_key_suffixes())
        if group_size == 1:
            return list(results)
        result_count = len(results)
        if not (self.storage_config and self.storage_config.should_split_heads):
            result_count -= result_count % group_size
        return [
            all(results[i : i + group_size]) for i in range(0, result_count, group_size)
        ]

    # ------------------------------------------------------------------
    # Zero-copy v1 interface
    # ------------------------------------------------------------------
    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        if self._kv_anchor_is_logical:
            return [True] * len(keys)

        key_strs, buffer_ptrs, buffer_sizes = self._batch_preprocess(keys, host_indices)

        # Normalize sizes to list of per-key sizes
        if isinstance(buffer_sizes, int):
            sizes = [buffer_sizes] * len(key_strs)
        elif isinstance(buffer_sizes, list) and len(buffer_sizes) == 1:
            sizes = buffer_sizes * len(key_strs)
        else:
            sizes = list(buffer_sizes)

        total_bytes = sum(sizes)
        logger.debug(
            "[UMBPStore] batch_get_v1: calling UMBP BatchGet: "
            "keys=%d expanded_keys=%d total_bytes=%d",
            len(keys),
            len(key_strs),
            total_bytes,
        )
        get_results = self.client.batch_get_into_ptr(key_strs, list(buffer_ptrs), sizes)
        success_count = sum(1 for r in get_results if r)
        logger.debug(
            "[UMBPStore] batch_get_v1: UMBP BatchGet done: success=%d/%d",
            success_count,
            len(get_results),
        )
        return self._batch_postprocess(get_results)

    def _compute_expanded_depths(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo]
    ) -> List[int]:
        """Compute per-expanded-key depth values from prefix_keys metadata.

        depth = len(prefix_keys) + page_index_within_node.
        All key variants of the same page (K, V, multi-rank) share the same depth.
        Returns an empty list if no metadata is available (caller falls back to plain LRU).
        """
        prefix_keys = getattr(extra_info, "prefix_keys", None) if extra_info else None
        if prefix_keys is None:
            return []

        prefix_len = len(prefix_keys)
        depths_per_page = [prefix_len + i for i in range(len(keys))]

        # Expand to match the key_strs layout produced by _batch_preprocess.
        objects_per_page = len(self._anchor_key_suffixes())
        return [depth for depth in depths_per_page for _ in range(objects_per_page)]

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        # Follower never writes (CacheController also sets backup_skip, but guard here too)
        if self.is_mla_follower:
            page_count = len(host_indices) // self.mem_pool_host.page_size
            return [True] * page_count

        if self._kv_anchor_is_logical:
            return [True] * len(keys)

        key_strs, buffer_ptrs, buffer_sizes = self._batch_preprocess(keys, host_indices)

        if isinstance(buffer_sizes, int):
            sizes = [buffer_sizes] * len(key_strs)
        elif isinstance(buffer_sizes, list) and len(buffer_sizes) == 1:
            sizes = buffer_sizes * len(key_strs)
        else:
            sizes = list(buffer_sizes)

        expanded_depths = self._compute_expanded_depths(keys, extra_info)

        total_bytes = sum(sizes)
        logger.debug(
            "[UMBPStore] batch_set_v1: calling UMBP BatchPut: "
            "keys=%d expanded_keys=%d total_bytes=%d with_depth=%s",
            len(keys),
            len(key_strs),
            total_bytes,
            bool(expanded_depths),
        )

        if expanded_depths:
            put_results = self.client.batch_put_from_ptr_with_depth(
                key_strs, list(buffer_ptrs), sizes, expanded_depths
            )
        else:
            put_results = self.client.batch_put_from_ptr(
                key_strs, list(buffer_ptrs), sizes
            )

        success_count = sum(1 for r in put_results if r)
        logger.debug(
            "[UMBPStore] batch_set_v1: UMBP BatchPut done: success=%d/%d",
            success_count,
            len(put_results),
        )
        return self._batch_postprocess(put_results, is_set_operate=True)

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        """Return count of consecutive existing keys from start."""
        query_keys, key_multiplier = self._anchor_keys(keys)
        hit_count = self.client.batch_exists_consecutive(query_keys)
        return hit_count // key_multiplier

    # ------------------------------------------------------------------
    # Multi-pool v2 interface
    # ------------------------------------------------------------------
    def _get_hybrid_page_component_keys(
        self,
        page_keys,
        transfer: PoolTransfer,
        *,
        rank_suffix: Optional[str] = None,
        host_pool=None,
    ):
        """Expand logical page keys for one hybrid side pool."""
        pool_name = transfer.name
        if host_pool is None:
            host_pool = self.registered_pools.get(pool_name)
        if host_pool is None:
            raise ValueError(f"Unregistered UMBP hybrid pool: {pool_name}")

        kv_rank_suffix = self.kv_rank_suffix if rank_suffix is None else rank_suffix
        mha_suffix = (
            getattr(self, "mha_suffix", kv_rank_suffix)
            if rank_suffix is None
            else rank_suffix
        )

        components = getattr(host_pool, "components", None)
        if pool_name == PoolName.MAMBA:
            conv_num = len(getattr(host_pool, "conv_buffer", None) or [])
            suffixes = [f"_{mha_suffix}_conv_{i}" for i in range(conv_num)]
            if getattr(host_pool, "temporal_state_elem_size", 1) > 0:
                suffixes = [f"_{mha_suffix}_temporal"] + suffixes
        elif components is not None and len(components) == 1:
            suffixes = [f"_{kv_rank_suffix}_{pool_name}"]
        elif components is not None and len(components) == 2:
            # Packed DevicePoolEntry K/V components share one stored object.
            suffixes = (
                [f"_{mha_suffix}_{pool_name}"]
                if host_pool.packed
                else [
                    f"_{mha_suffix}_{pool_name}_k",
                    f"_{mha_suffix}_{pool_name}_v",
                ]
            )
        elif components is not None:
            raise ValueError(
                f"Unsupported UMBP component count for pool {pool_name}: "
                f"{len(components)}"
            )
        elif self.is_mla_backend:
            suffixes = [f"_{kv_rank_suffix}_{pool_name}"]
        elif getattr(host_pool, "v_buffer", None) is not None:
            suffixes = [
                f"_{mha_suffix}_{pool_name}_k",
                f"_{mha_suffix}_{pool_name}_v",
            ]
        else:
            suffixes = [f"_{mha_suffix}_{pool_name}"]

        component_keys = [
            f"{page_key}{suffix}" for page_key in page_keys for suffix in suffixes
        ]
        component_keys = [self._namespace_key(key) for key in component_keys]
        return component_keys, len(suffixes)

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        kv_pages = (
            len(keys)
            if self._kv_anchor_is_logical
            else self.batch_exists(keys, extra_info)
        )
        hit_count: dict = {PoolName.KV: kv_pages} if kv_pages else {}
        final_pages = kv_pages

        for transfer in pool_transfers or []:
            if final_pages == 0:
                break
            component_keys, multiplier = self._get_hybrid_page_component_keys(
                keys[:final_pages], transfer
            )
            exists = list(self.client.batch_exists(component_keys))
            if len(exists) != len(component_keys):
                logger.error(
                    "UMBP v2 batch_exists result-size mismatch for pool %s: "
                    "expected=%d actual=%d; treating the storage prefix as a miss",
                    transfer.name,
                    len(component_keys),
                    len(exists),
                )
                final_pages = 0
                break
            page_exists = [
                all(exists[i * multiplier : (i + 1) * multiplier])
                for i in range(final_pages)
            ]
            boundary = 0
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = (
                    page_exists.index(False) if False in page_exists else final_pages
                )
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                for prefix_len in range(final_pages, 0, -1):
                    if all(
                        page_exists[i]
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    ):
                        boundary = prefix_len
                        break
            if boundary:
                hit_count[transfer.name] = boundary
            final_pages = min(final_pages, boundary)

        return PoolTransferResult(final_pages, hit_count)

    def _batch_io_v2(self, transfers: List[PoolTransfer], is_set: bool) -> dict:
        """Unified per-pool zero-copy I/O. Returns {pool_name: per-page bools}."""
        results: dict = {}
        for transfer in transfers:
            host_pool = self.registered_pools.get(transfer.name)
            if host_pool is None:
                raise ValueError(f"Unregistered UMBP hybrid pool: {transfer.name}")
            keys = transfer.keys or []
            host_indices = transfer.host_indices
            page_size = getattr(host_pool, "page_size", 1) or 1
            if not keys or host_indices is None:
                results[transfer.name] = [False] * len(keys)
                continue
            if len(keys) != len(host_indices) // page_size:
                raise ValueError(
                    f"UMBP v2 pool {transfer.name} has {len(keys)} keys for "
                    f"{len(host_indices)} indices with page_size={page_size}."
                )

            key_strs, multiplier = self._get_hybrid_page_component_keys(keys, transfer)
            ptrs, sizes = host_pool.get_page_buffer_meta(host_indices)
            if not len(key_strs) == len(ptrs) == len(sizes):
                raise ValueError(
                    f"UMBP v2 buffer-meta mismatch for pool {transfer.name}: "
                    f"keys={len(key_strs)} ptrs={len(ptrs)} sizes={len(sizes)}"
                )

            operation = (
                self.client.batch_put_from_ptr
                if is_set
                else self.client.batch_get_into_ptr
            )
            io_results = [bool(value) for value in operation(key_strs, ptrs, sizes)]
            if len(io_results) != len(key_strs):
                logger.error(
                    "UMBP v2 %s result-size mismatch for pool %s: "
                    "expected=%d actual=%d; treating every page as failed",
                    "set" if is_set else "get",
                    transfer.name,
                    len(key_strs),
                    len(io_results),
                )
                results[transfer.name] = [False] * len(keys)
                continue

            results[transfer.name] = [
                all(io_results[i * multiplier : (i + 1) * multiplier])
                for i in range(len(keys))
            ]
        return results

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        return self._batch_io_v2(transfers, is_set=False)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict:
        return self._batch_io_v2(transfers, is_set=True)

    # ------------------------------------------------------------------
    # Legacy ABC interface (required by HiCacheStorage)
    # ------------------------------------------------------------------
    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        if target_location is None or target_sizes is None:
            return None
        ok = self.client.get_into_ptr(key, target_location, target_sizes)
        return target_location if ok else None

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> int:
        if not keys:
            return 0
        assert len(keys) == len(target_locations) == len(target_sizes)
        results = self.client.batch_get_into_ptr(
            keys,
            list(target_locations),
            list(target_sizes),
        )
        for i, ok in enumerate(results):
            if not ok:
                return i
        return len(keys)

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        if self.is_mla_follower:
            return True
        if target_location is None or target_sizes is None:
            return False
        return self.client.put_from_ptr(key, target_location, target_sizes)

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        if not keys:
            return False
        if self.is_mla_follower:
            return True
        assert len(keys) == len(target_locations) == len(target_sizes)
        results = self.client.batch_put_from_ptr(
            keys,
            list(target_locations),
            list(target_sizes),
        )
        return all(results)

    def exists(self, key: str) -> bool:
        return self.client.exists(key)

    def clear(self) -> None:
        self.client.clear()

    def flush(self) -> bool:
        if self.client is None or not hasattr(self.client, "flush"):
            return True
        return bool(self.client.flush())

    def close(self) -> None:
        if getattr(self, "_kv_events_subscriber", None) is not None:
            try:
                self._kv_events_subscriber.stop()
            except Exception:
                logger.exception("KVEventsSubscriber stop during close failed")
            self._kv_events_subscriber = None
        if getattr(self, "client", None) is None:
            return
        try:
            self.flush()
        except Exception:
            logger.exception("UMBPStore flush during close failed")
        self.client = None


class KVEventsSubscriber:
    """Subscribe to SGLang KV cache events published over ZMQ and forward
    them to the UMBP Master via ``umbp_client``.

    Runs a background thread that receives :class:`KVEventBatch` messages
    from a ``ZmqEventPublisher`` and dispatches each individual event to
    :meth:`on_event`.

    Parameters
    ----------
    umbp_client:
        The ``UMBPClient`` instance owned by the parent ``UMBPStore``.
        Will be used to publish events to the UMBP Master.
    endpoint:
        ZMQ endpoint of the SGLang publisher, e.g. ``"tcp://localhost:5557"``.
        For DP attention rank *N*, the port is offset by *N* (rank 0 → 5557,
        rank 1 → 5558, …).
    topic:
        Topic filter passed to ``zmq.SUBSCRIBE``.  Must match the ``topic``
        set in ``KVEventsConfig`` on the server side.  Empty string subscribes
        to everything.
    poll_timeout_ms:
        How long (in milliseconds) the receiver thread waits for a message
        before looping and checking the stop flag.
    """

    def __init__(
        self,
        umbp_client: Any,
        endpoint: str = "tcp://localhost:5557",
        topic: str = "",
        poll_timeout_ms: int = 100,
        dp_rank: Optional[int] = None,
    ) -> None:
        self._umbp_client = umbp_client
        self._endpoint = endpoint
        self._topic = topic
        self._poll_timeout_ms = poll_timeout_ms
        # When set, only process events whose attn_dp_rank matches (DP mode).
        self._dp_rank = dp_rank
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Cache UMBPTierType constants to avoid repeated attribute lookups.
        import mori.umbp as _umbp_mod

        _tier = _umbp_mod.UMBPTierType
        self._tier_hbm = _tier.HBM
        self._tier_dram = _tier.DRAM

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the subscriber background thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="kv-events-subscriber",
        )
        self._thread.start()
        logger.info(
            "KVEventsSubscriber started: endpoint=%s, topic=%r",
            self._endpoint,
            self._topic,
        )

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the subscriber thread to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        logger.info("KVEventsSubscriber stopped")

    # ------------------------------------------------------------------
    # Event handler
    # ------------------------------------------------------------------

    def _medium_to_tier(self, medium: Optional[str]) -> Any:
        """Map a KV event medium string to a UMBPTierType value.

        ``StorageMedium.GPU`` ("GPU") maps to HBM (GPU on-chip memory).
        All other values (CPU pinned, unknown) map to DRAM.
        """
        # kv_events.py exposes the enum class ``StorageMedium`` (not a
        # module-level ``MEDIUM_GPU`` constant — that import was removed when
        # the file was reorganised but this consumer was never updated, so
        # PD-disagg paths crash here when KVEventsSubscriber receives the
        # first GPU-tier event). Compare against the enum value's string.
        from sglang.srt.disaggregation.kv_events import StorageMedium

        return self._tier_hbm if medium == StorageMedium.GPU.value else self._tier_dram

    def on_event(
        self, event: Any, batch_ts: float, attn_dp_rank: Optional[int]
    ) -> None:
        """Called once per individual KV cache event.

        Translates SGLang KV cache events into UMBP external KV block
        report / revoke calls so the UMBP Master can track which GPU/CPU
        blocks are available on each node for cross-node cache lookup.

        Parameters
        ----------
        event:
            One of :class:`~sglang.srt.disaggregation.kv_events.BlockStored`,
            :class:`~sglang.srt.disaggregation.kv_events.BlockRemoved`, or
            :class:`~sglang.srt.disaggregation.kv_events.AllBlocksCleared`.
        batch_ts:
            Unix timestamp of the :class:`KVEventBatch` that contained this event.
        attn_dp_rank:
            DP attention rank that produced the event, or ``None`` for rank 0.
        """
        from sglang.srt.disaggregation.kv_events import (
            AllBlocksCleared,
            BlockRemoved,
            BlockStored,
        )

        if self._dp_rank is not None:
            event_dp_rank = attn_dp_rank if attn_dp_rank is not None else 0
            if event_dp_rank != self._dp_rank:
                return

        if isinstance(event, BlockStored):
            hashes = [str(h) for h in event.block_hashes]
            tier = self._medium_to_tier(event.medium)
            # The external-KV API is keyed by (hashes, tier) only, so
            # component_types is logged for observability but not forwarded.
            if event.component_types is not None:
                logger.debug(
                    "BlockStored: %d hashes tier=%s components=%s (component "
                    "granularity not forwarded to UMBP master)",
                    len(hashes),
                    tier,
                    event.component_types,
                )
            ok = self._umbp_client.report_external_kv_blocks(hashes, tier)
            if not ok:
                logger.warning(
                    "report_external_kv_blocks failed for %d hashes (dp_rank=%s)",
                    len(hashes),
                    attn_dp_rank,
                )

        elif isinstance(event, BlockRemoved):
            hashes = [str(h) for h in event.block_hashes]
            tier = self._medium_to_tier(event.medium)
            # BlockRemoved is always whole-block, so a tier-level revoke is
            # correct without component granularity.
            ok = self._umbp_client.revoke_external_kv_blocks(hashes, tier)
            if not ok:
                logger.warning(
                    "revoke_external_kv_blocks failed for %d hashes (dp_rank=%s)",
                    len(hashes),
                    attn_dp_rank,
                )

        elif isinstance(event, AllBlocksCleared):
            # AllBlocksCleared wipes the local KV event publisher's cache. Ask
            # the master to clear this node's whole bucket for each tier this
            # subscriber can report, instead of sending a full hash list back.
            ok_hbm = self._umbp_client.revoke_all_external_kv_blocks_at_tier(
                self._tier_hbm
            )
            ok_dram = self._umbp_client.revoke_all_external_kv_blocks_at_tier(
                self._tier_dram
            )
            if ok_hbm is False or ok_dram is False:
                logger.warning(
                    "revoke_all_external_kv_blocks_at_tier (all-clear) failed "
                    "(hbm=%s dram=%s)",
                    ok_hbm,
                    ok_dram,
                )

        else:
            logger.debug(
                "KVEventsSubscriber: unhandled event type %s", type(event).__name__
            )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run(self) -> None:
        import zmq
        from msgspec.msgpack import Decoder

        from sglang.srt.disaggregation.kv_events import KVEventBatch

        decoder = Decoder(type=KVEventBatch)
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.connect(self._endpoint)
        sub.setsockopt_string(zmq.SUBSCRIBE, self._topic)
        logger.debug(
            "KVEventsSubscriber connected to %s, topic=%r", self._endpoint, self._topic
        )

        try:
            while not self._stop_event.is_set():
                if not sub.poll(self._poll_timeout_ms):
                    continue
                try:
                    parts = sub.recv_multipart()
                    # Publisher sends: [topic, seq_bytes, payload]
                    if len(parts) != 3:
                        logger.warning(
                            "Unexpected frame count %d from publisher", len(parts)
                        )
                        continue
                    _, _seq_bytes, payload = parts
                    batch = decoder.decode(payload)
                    for event in batch.events:
                        self.on_event(event, batch.ts, batch.attn_dp_rank)
                except Exception:
                    logger.exception("KVEventsSubscriber error decoding message")
        finally:
            sub.close(linger=0)
