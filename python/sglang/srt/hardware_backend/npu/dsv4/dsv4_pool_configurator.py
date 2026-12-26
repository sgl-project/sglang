from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
    pa_nd_num_pages,
)
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator


class DSV4NPUPoolConfigurator(DSV4PoolConfigurator):
    """Budget the Ascend KV layouts and reserved pages."""

    def __init__(self, kvc: KVCacheConfigurator):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        cfg = kvc.model_config
        model_ratios = cfg.compress_ratios
        stage_ratios = model_ratios[
            kvc.layer_info.start_layer : kvc.layer_info.end_layer
        ]
        arch35 = is_npu_arch35()
        encoder_replay = get_exec().features.enable_encoder_swa_bounded_replay
        self._compressed_layout = None
        for ratio in model_ratios:
            if ratio in NPUDSV4KVLayout.COMPRESSED_RATIOS:
                self._compressed_layout = NPUDSV4KVLayout.resolve(
                    arch35=arch35, is_v41=True, ratio=ratio
                )
                break
        self._draft_swa_layers = 0
        if (
            self._compressed_layout is NPUDSV4KVLayout.V41_BF16
            and kvc.spec_algorithm.is_dspark()
            and not encoder_replay
        ):
            # A3 draft stages own only a BF16 SWA pool, not compressed KV/indexers.
            aux = kvc.spec_aux_config
            self._draft_swa_layers = int(
                aux.dspark_num_stages or aux.dflash_draft_num_layers or 0
            )
            assert self._draft_swa_layers > 0, "DSpark draft layer count is required"
            self._draft_kv_priced_exactly = True
        v4_layout = NPUDSV4KVLayout.for_v4(arch35, cfg.hf_config)
        self._bf16_v4 = (
            v4_layout is NPUDSV4KVLayout.V4_FULL_BF16
            and self._compressed_layout is None
        )
        head_dims = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
        self._kv_info = {}
        for ratio in {0, *stage_ratios}:
            layout = v4_layout
            if self._compressed_layout is not None:
                layout = NPUDSV4KVLayout.resolve(
                    arch35=arch35, is_v41=True, ratio=ratio
                )
            self._kv_info[ratio] = layout.kv_info(*head_dims)
        k, scale, k_dtype, scale_dtype = v4_layout.indexer_kv_info(cfg.index_head_dim)
        c4_indexer_bytes = k * k_dtype.itemsize + scale * scale_dtype.itemsize

        super().__init__(
            kvc, row_bytes=(self._kv_info[0].bytes_per_token, c4_indexer_bytes)
        )

        if encoder_replay:
            from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
                get_draft_swa_ring_size,
                uses_draft_swa_ring,
            )
            from sglang.srt.mem_cache.dsv41_request_window import (
                RequestWindowSpec,
                request_window_workspace_rows,
            )

            slots = self._get_num_req_slots(
                self.requested_max_running_requests_per_worker
            )
            draft_tokens = self.online_c128_mtp_max_draft_tokens
            spec = RequestWindowSpec.create(
                num_slots=slots,
                layers=self.num_layers_total,
                page_size=self.page_size,
                capacity=self.sliding_window_size + draft_tokens,
                workspace_rows=request_window_workspace_rows(
                    slots, self.sliding_window_size, draft_tokens
                ),
                kv_layout=self._kv_info[0],
            )
            draft_bytes = 0
            if kvc.spec_algorithm.is_dspark() and uses_draft_swa_ring():
                aux = kvc.spec_aux_config
                layers = int(aux.dspark_num_stages or aux.dflash_draft_num_layers or 0)
                ring = get_draft_swa_ring_size(
                    self.sliding_window_size, draft_tokens, self.page_size
                )
                pages = pa_nd_num_pages(slots * ring, self.page_size)
                # DSpark reads V4 rows even when the target stores a V4.1 window.
                draft_row = v4_layout.kv_info(*head_dims)
                draft_bytes = pages * layers * draft_row.page_bytes(self.page_size)
            self.request_window_bytes = max(
                self.request_window_bytes, spec.nbytes + draft_bytes
            )

    def _get_paged_kv_bytes_per_token(self, compress_ratio: int = 0) -> float:
        return self._kv_info[compress_ratio].bytes_per_token

    @property
    def num_swa_layers(self) -> int:
        return super().num_swa_layers + self._draft_swa_layers

    @property
    def low_ratio_index_bytes(self) -> int:
        if self._compressed_layout is None:
            return super().low_ratio_index_bytes
        k, scale, k_dtype, scale_dtype = self._compressed_layout.indexer_kv_info(
            self.indexer_head_dim
        )
        return k * k_dtype.itemsize + scale * scale_dtype.itemsize

    def _c2_state_bank_layout(
        self, num_req_slots: int, ring_size: int
    ) -> tuple[int, int]:
        if self._compressed_layout is NPUDSV4KVLayout.V41_BF16:
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
                get_a3_c2_state_bank_count,
            )

            num_req_slots = get_a3_c2_state_bank_count(num_req_slots)
        # Both NPU pools expose complete rings via state_cache_page_size.
        return num_req_slots, ring_size

    def _get_low_ratio_kv_padding_bytes(self, full_tokens: int) -> float:
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
        )

        padding_bytes = 0
        if self._bf16_v4:
            from sglang.srt.runtime_context import get_schedule

            # SWA, C4 and C4 index K each reserve one native page. C128
            # uses an independently paged sidecar, including a partial tail.
            c4 = self.page_size // 4 * (self.kv_bytes + self.indexer_bytes_per_token)
            page = get_schedule().c128_page_size
            rows = full_tokens // 128
            c128 = (pa_nd_num_pages(rows, page) * page - rows) * self.kv_bytes
            return (
                self.page_size * self.kv_bytes * self.num_swa_layers
                + c4 * self.num_layers(4)
                + c128 * self.num_layers(128)
            )

        if not self.encoder_replay and (
            self._compressed_layout is not None or self.swa_cap_tokens is None
        ):
            padding_bytes = self.page_size * self.kv_bytes * self.num_swa_layers

        if self._compressed_layout is not None:
            for ratio in (1, 2):
                num_layers = self.num_layers(ratio)
                if not num_layers:
                    continue
                # FULL capacity is aligned, so main KV allocates one reserved page.
                page = self.page_size // ratio
                main_padding = page * self._get_paged_kv_bytes_per_token(ratio)
                index_size = (full_tokens + self.page_size) // ratio
                index_page = DSV41_INDEX_PAGE_SIZE
                index_rows = pa_nd_num_pages(index_size, index_page) * index_page
                index_padding = (
                    index_rows - full_tokens // ratio
                ) * self.low_ratio_index_bytes
                padding_bytes += (main_padding + index_padding) * num_layers
            # A3 V4.1 uses the unscaled physical padding budget.
            if self._compressed_layout is NPUDSV4KVLayout.V41_BF16:
                return padding_bytes

        return padding_bytes * self._spec_infl
