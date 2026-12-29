"""SAIL DSA request accounting and disaggregated cache transfer policies."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

logger = logging.getLogger(__name__)


def dsa_request_table_bytes(config: KVCacheConfigurator, token_capacity: int) -> int:
    """Reserve the int32 request table before allocating ordinary DSA KV pages."""
    from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width

    # The final budget can only decrease this upper bound on the row count.
    requests = config.resolve_max_num_reqs(token_capacity)
    rows = config._req_pool_rows(requests) + config._req_pool_pre_alloc_size() + 1
    columns = get_req_to_token_row_width(config.model_config.context_len)
    return rows * columns * 4


def register_staging_memory(
    manager: MooncakeKVManager, key, ptr: int, size: int
) -> None:
    """Mooncake records the key before registering it with the engine."""
    try:
        manager.transport.register(key, ptr, size, manager.kv_args.gpu_id)
    except Exception:
        try:
            manager.transport.deregister([key])
        except Exception:
            logger.warning("Failed to deregister staging memory", exc_info=True)
        raise


def init_dcp_pack_buffers(manager: MooncakeKVManager, dcp_size: int) -> Optional[str]:
    """Roll back newly registered buffers before rejecting an incompatible peer."""
    registered = set(manager._staging_keys)
    try:
        manager._init_dcp_pack_buffers_once(dcp_size, include_draft=True)
    except Exception as exc:
        for ptr in reversed(list(manager._staging_keys)):
            if ptr in registered:
                continue
            try:
                manager.transport.deregister([manager._staging_keys[ptr]])
                del manager._staging_keys[ptr]
            except Exception:
                logger.warning(
                    "Failed to deregister DCP pack buffer during rollback",
                    exc_info=True,
                )
        return f"DCP pack buffer initialization failed: {exc}"
    return None
