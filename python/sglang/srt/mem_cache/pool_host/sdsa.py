from __future__ import annotations

from sglang.srt.mem_cache.device_pool_info import IndexKeyBufferInfo, IndexKeyLayout
from sglang.srt.mem_cache.pool_host.qsa import QSAIndexerPoolHost


class SdsaIndexerPoolHost(QSAIndexerPoolHost):
    """Page-row mirror of SDSA index keys: one key per KV token, indexed by KV slot.

    The rows move as whole KV pages like QSA's compressed keys; this class only
    admits the uncompressed case, so QSA keeps rejecting it."""

    def __init__(
        self,
        buffer_info: IndexKeyBufferInfo,
        pool_name: str = "sdsa_indexer",
        **kwargs,
    ):
        if (
            buffer_info.key_layout is not IndexKeyLayout.KEY_ROWS
            or buffer_info.compress_ratio != 1
        ):
            raise ValueError(
                "SDSA index host requires one key row per KV token, got "
                f"key_layout={buffer_info.key_layout}, "
                f"compress_ratio={buffer_info.compress_ratio}"
            )
        super().__init__(buffer_info, pool_name=pool_name, **kwargs)
