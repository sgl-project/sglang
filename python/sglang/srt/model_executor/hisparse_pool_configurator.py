"""GPU index and resident workspace sizing for the HiSparse HiCache backend."""

import math

from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseHiCacheBuffer
from sglang.srt.mem_cache.sparsity.factory import parse_hisparse_hicache_config
from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator


class HiSparseHiCachePoolConfigurator(DefaultPoolConfigurator):
    def __init__(self, kvc):
        self._config = parse_hisparse_hicache_config(
            model_top_k=kvc.model_config.hf_text_config.index_topk
        )
        self._row_width = get_req_to_token_row_width(kvc.model_config.context_len)
        super().__init__(kvc)

    def _compute_dsa_indexer_cell_size(self, **kwargs) -> int:
        index_bytes = super()._compute_dsa_indexer_cell_size(**kwargs)
        return math.ceil(index_bytes * (1 + self._config.expansion_ratio))

    def _token_capacity(self, available_bytes: int, page_size: int) -> int:
        # Request rows depend on token capacity. Find the largest page count
        # that fits both KV and the workspace allocated for those rows.
        kvc = self._kvc
        lo, hi = 0, super()._token_capacity(available_bytes, page_size) // page_size
        while lo < hi:
            mid = (lo + hi + 1) // 2
            tokens = mid * page_size
            requests = kvc.resolve_max_num_reqs(tokens, log_adjustment=False)
            rows = kvc._req_pool_rows(requests) + kvc._req_pool_pre_alloc_size() + 1
            workspace_bytes = HiSparseHiCacheBuffer.workspace_bytes(
                rows=rows,
                context=self._row_width,
                layers=self._num_layers,
                top_k=self._config.top_k,
                buffer_tokens=self._config.buffer_tokens,
            )
            if tokens * self._cell_size + workspace_bytes <= available_bytes:
                lo = mid
            else:
                hi = mid - 1
        return lo * page_size
