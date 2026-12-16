"""DeepSeek-V4.1 native MXFP4 KV pool on gfx950.

Each owner layer gets a uint8 [physical_rows, 368] buffer of row368 MXFP4 rows
(E2M1 NoPE with UE8M0/32 scales, then BF16 RoPE). ``kv_buffer`` views the same
bytes as whole pages, so allocation accounting, HiCache host mirrors and page
copies treat it like any other paged KV buffer. The allocator owns token
lifetimes; stores mask allocator padding (location <= 0) on device.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional, Sequence, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.format import (
    DSV41_ROW_BYTES,
    DSV41MXFP4Views,
    make_dsv41_mxfp4_views,
)
from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.norm_rope_store import (
    dsv41_mxfp4_norm_rope_store,
)
from sglang.kernels.ops.kvcache.dsv41_mxfp4_store import dsv41_mxfp4_store_kv
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.deepseek_v4_buffer_info import DSV4PagedBufferInfo
from sglang.srt.mem_cache.memory_pool import KVCache


class DSV41MXFP4PoolConfig(msgspec.Struct, frozen=True):
    """Size in token slots, physical page size, and the allocator's page size.

    The allocator can address ``size + global_page_size - 1`` because it keeps
    a complete dummy logical page; physical pages may be smaller.
    """

    size: int
    page_size: int
    global_page_size: int

    def __post_init__(self) -> None:
        if self.size < 0 or self.page_size <= 0 or self.global_page_size <= 0:
            raise ValueError(
                "MXFP4 pool needs nonnegative size and positive page sizes"
            )
        if self.global_page_size % self.page_size:
            raise ValueError("MXFP4 physical pages must divide the allocator page size")

    @property
    def num_pages(self) -> int:
        return (
            self.size + self.global_page_size + self.page_size - 1
        ) // self.page_size

    @property
    def num_rows(self) -> int:
        return self.num_pages * self.page_size


class DSV41MXFP4RowPool:
    """Fixed row buffers per owner layer plus stable row and page views."""

    def __init__(
        self,
        config: DSV41MXFP4PoolConfig,
        *,
        owner_layers: Sequence[int],
        device: str | torch.device,
    ) -> None:
        owners = tuple(owner_layers)
        if not owners or len(set(owners)) != len(owners) or min(owners) < 0:
            raise ValueError(
                "MXFP4 row-pool owners must be distinct nonnegative layers"
            )
        self.config = config
        self.page_size = config.page_size
        self.num_pages = config.num_pages
        self.num_rows = config.num_rows
        self._owner_index = {layer: index for index, layer in enumerate(owners)}
        self.kv_buffer = tuple(
            torch.zeros(
                (self.num_rows, DSV41_ROW_BYTES), dtype=torch.uint8, device=device
            )
            for _ in owners
        )
        self._views = tuple(make_dsv41_mxfp4_views(raw) for raw in self.kv_buffer)
        self._pages = tuple(
            raw.view(self.num_pages, self.page_size, DSV41_ROW_BYTES)
            for raw in self.kv_buffer
        )

    @property
    def allocation_bytes(self) -> int:
        return sum(raw.numel() for raw in self.kv_buffer)

    def views(self, owner_layer: int) -> DSV41MXFP4Views:
        return self._views[self._owner_index[owner_layer]]

    def page_buffer(self, owner_layer: int) -> torch.Tensor:
        return self._pages[self._owner_index[owner_layer]]

    def store_paged_rows(
        self,
        owner_layer: int,
        values: torch.Tensor,
        locations: torch.Tensor,
        *,
        active_rows: torch.Tensor | None = None,
    ) -> None:
        """Store finished [rows, 512] values at allocator locations (<= 0 is padding)."""
        dsv41_mxfp4_store_kv(
            values,
            self.views(owner_layer),
            locations=locations,
            active_rows=active_rows,
            paged_locations=True,
        )

    def store_swa_norm_rope_rows(
        self,
        owner_layer: int,
        locations: torch.Tensor,
        kv: torch.Tensor,
        kv_weight: torch.Tensor,
        eps: float,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
        *,
        q: torch.Tensor | None = None,
        active_rows: torch.Tensor | None = None,
        paged_locations: bool = False,
    ) -> None:
        """Fused SWA RMSNorm + RoPE + MXFP4 store (target, draft, or inject)."""
        dsv41_mxfp4_norm_rope_store(
            kv,
            kv_weight,
            eps,
            freqs_cis,
            positions,
            locations,
            self.views(owner_layer),
            q=q,
            active_rows=active_rows,
            paged_locations=paged_locations,
        )


class DeepSeekV41MXFP4KVPool(KVCache):
    """Native row368 MXFP4 bytes (NoPE E2M1 + UE8M0/32 scales, BF16 RoPE).

    ``kv_buffer`` holds whole-page byte rows, so allocation accounting and the
    HiCache host mirror copy pages exactly like the FP8 pool; attention reads
    ``get_mxfp4_views``.
    """

    is_native_mxfp4 = True
    kv_layout = None

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        kv_layout=None,
        global_page_size: Optional[int] = None,
    ):
        super().__init__(
            size,
            page_size,
            dtype,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
        )
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.kv_cache_total_dim = DSV41_ROW_BYTES
        self.bytes_per_page_padded = page_size * DSV41_ROW_BYTES
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                self.row_pool = DSV41MXFP4RowPool(
                    DSV41MXFP4PoolConfig(
                        size, page_size, global_page_size or page_size
                    ),
                    owner_layers=range(layer_num),
                    device=device,
                )
        self.kv_buffer = [
            self.row_pool.page_buffer(layer).view(
                self.row_pool.num_pages, self.bytes_per_page_padded
            )
            for layer in range(layer_num)
        ]

    def get_bytes_per_token(self) -> int:
        return DSV41_ROW_BYTES

    def get_kv_size_bytes(self) -> int:
        return self.row_pool.allocation_bytes

    def paged_buffer_info(self) -> DSV4PagedBufferInfo:
        return DSV4PagedBufferInfo.from_buffers(
            self.kv_buffer, page_slots=self.page_size, layout="mxfp4_row368"
        )

    def get_mxfp4_views(self, layer_id: int):
        return self.row_pool.views(layer_id)

    def set_key_buffer_fused(self, layer_id, loc, cache_k, freqs_cis=None) -> None:
        assert freqs_cis is None, "native MXFP4 rows store finished (rotated) values"
        self.row_pool.store_paged_rows(layer_id, cache_k, loc)

    def set_kv_buffer(self, *args, **kwargs) -> None:
        raise NotImplementedError()

    def get_key_buffer(self, layer_id: int):
        raise NotImplementedError()

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError()

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError()
