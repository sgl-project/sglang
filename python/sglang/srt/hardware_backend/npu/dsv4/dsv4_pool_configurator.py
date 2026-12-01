from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
    get_a3_c2_state_bank_count,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    get_dsv4_indexer_bytes_per_token,
)
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator


class DSV4NPUPoolConfigurator(DSV4PoolConfigurator):
    """Budget the Ascend KV layouts and reserved pages."""

    def _init_row_bytes(self, model_ratios: Sequence[int]) -> None:
        arch35 = is_npu_arch35()
        self._is_v41 = any(
            ratio in NPUDSV4KVLayout.COMPRESSED_RATIOS for ratio in model_ratios
        )
        self._npu_low_ratio_bf16 = self._is_v41 and not arch35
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
        self.low_ratio_index_bytes = get_dsv4_indexer_bytes_per_token(
            self.indexer_head_dim,
            use_fp4_indexer=not self._npu_low_ratio_bf16,
            use_bf16_indexer=self._npu_low_ratio_bf16,
        )

    def _get_paged_kv_bytes_per_token(self, compress_ratio: int = 0) -> float:
        return self._npu_kv_row_bytes[compress_ratio]

    def _get_extra_paged_swa_layers(self, kvc: KVCacheConfigurator) -> int:
        if (
            self._npu_low_ratio_bf16
            and kvc.spec_algorithm.is_dspark()
            and not self.encoder_replay
        ):
            # A3 DSpark reserves one BF16 paged SWA pool per draft stage.
            aux = kvc.spec_aux_config
            draft_layers = int(
                aux.dspark_num_stages or aux.dflash_draft_num_layers or 0
            )
            assert draft_layers > 0, "DSpark draft layer count is required"
            return draft_layers
        return 0

    def _get_low_ratio_kv_padding_bytes(self, full_tokens: int) -> float:
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
        )

        padding_bytes = 0
        if self._is_v41 or self.swa_cap_tokens is None:
            draft_layers = getattr(self, "_npu_dspark_draft_layers", None)
            if draft_layers is None:
                draft_layers = self._extra_paged_swa_layers
            swa_layers = self.num_swa_layers + draft_layers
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

    def _get_c2_state_row_layout(
        self, num_req_slots: int, ring_size: int
    ) -> tuple[int, int]:
        if self._npu_low_ratio_bf16:
            # A3 requests a 3-D view with state_cache_page_size=ring_size.
            return get_a3_c2_state_bank_count(num_req_slots), ring_size
        return super()._get_c2_state_row_layout(num_req_slots, ring_size)
