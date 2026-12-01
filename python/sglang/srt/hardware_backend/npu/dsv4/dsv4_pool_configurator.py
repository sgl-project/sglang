from __future__ import annotations

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
)
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator


class DSV4NPUPoolConfigurator(DSV4PoolConfigurator):
    """Budget the Ascend KV layouts and reserved pages."""

    def _init_row_bytes(self, model_ratios: list[int]) -> None:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        arch35 = is_npu_arch35()
        self._is_v41 = any(
            ratio in NPUDSV4KVLayout.COMPRESSED_RATIOS for ratio in model_ratios
        )
        v4_layout = NPUDSV4KVLayout.V4_FP8 if arch35 else NPUDSV4KVLayout.V4_BF16
        self._npu_kv_row_bytes: dict[int, int] = {}
        for ratio in (0, *self.stage_owner_layers):
            layout = v4_layout
            if self._is_v41:
                if ratio == 0:
                    layout = (
                        NPUDSV4KVLayout.V41_SWA_FP8
                        if arch35
                        else NPUDSV4KVLayout.V41_BF16
                    )
                elif ratio in NPUDSV4KVLayout.COMPRESSED_RATIOS:
                    layout = (
                        NPUDSV4KVLayout.V41_CMP_FP4
                        if arch35
                        else NPUDSV4KVLayout.V41_BF16
                    )
            dim, dtype = layout.kv_info(self.qk_nope_head_dim, self.qk_rope_head_dim)
            self._npu_kv_row_bytes[ratio] = dim * dtype.itemsize
        self.kv_bytes = self._npu_kv_row_bytes[0]
        k, scale, k_dtype, scale_dtype = v4_layout.indexer_kv_info(
            self.indexer_head_dim
        )
        self.indexer_bytes_per_token = (
            k * k_dtype.itemsize + scale * scale_dtype.itemsize
        )

    def _get_paged_kv_bytes_per_token(self, compress_ratio: int = 0) -> float:
        return self._npu_kv_row_bytes[compress_ratio]

    def _get_low_ratio_kv_padding_bytes(self, full_tokens: int) -> float:
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
        )

        padding_bytes = 0
        if self._is_v41 or self.swa_cap_tokens is None:
            swa_layers = self.num_swa_layers + self._npu_dspark_draft_layers
            padding_bytes = self.page_size * self.kv_bytes * swa_layers

        if self._is_v41:
            for ratio in (1, 2):
                num_layers = self.num_layers(ratio)
                if not num_layers:
                    continue
                # FULL capacity is aligned, so main KV allocates one reserved page.
                page = self.page_size // ratio
                main_padding = page * self._get_paged_kv_bytes_per_token(ratio)
                index_size = (full_tokens + self.page_size) // ratio
                index_page = DSV41_INDEX_PAGE_SIZE
                index_rows = ((index_size + index_page + 1) // index_page) * index_page
                index_padding = (
                    index_rows - full_tokens // ratio
                ) * self.low_ratio_index_bytes
                padding_bytes += (main_padding + index_padding) * num_layers
            # A3 V4.1 uses the unscaled physical padding budget.
            if self._npu_low_ratio_bf16:
                return padding_bytes

        return padding_bytes * self._spec_infl
