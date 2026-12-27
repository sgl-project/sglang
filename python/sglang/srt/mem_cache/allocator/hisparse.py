from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4TokenToKVPool,
    HiSparseC4DevicePool,
)
from sglang.srt.mem_cache.hisparse_memory_pool import (
    HiSparseDSATokenToKVPool,
    HiSparseMHAMainPool,
)
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.platforms import current_platform

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool


class HiSparseAllocatorBase(BaseTokenToKVPoolAllocator):
    """A logical allocator paired with a HiSparse device-slot allocator through
    ``full_to_hisparse_device_index_mapping``."""

    @property
    def size_full(self) -> int:
        return self._size_full

    def get_kvcache(self):
        return self._kvcache

    def available_size(self) -> int:
        return min(
            self.logical_attn_allocator.available_size(),
            self.hisparse_attn_allocator.available_size() * self.compress_ratio,
        )

    def reclaim_for_prealloc(self, tree_cache, demand) -> str | None:
        # A decode preallocation takes logical rows only (alloc_logical_only)
        # and the budget prices only the logical pool, so reclaim there. The
        # device side is priced separately, per request, by the queue.
        return self.logical_attn_allocator.reclaim_for_prealloc(tree_cache, demand)

    def _init_hisparse_device_side(self, kvcache, num_logical_rows: int, mapped_pool):
        paged_allocator_cls = (
            current_platform.get_paged_allocator_cls() or PagedTokenToKVPoolAllocator
        )
        self.hisparse_attn_allocator = paged_allocator_cls(
            self._size_hisparse,
            self.hisparse_page_size,
            self.dtype,
            self.device,
            kvcache,
            self.need_sort,
        )
        self.full_to_hisparse_device_index_mapping = torch.cat(
            [
                torch.zeros(
                    num_logical_rows + self.hisparse_page_size,
                    dtype=torch.int64,
                    device=self.device,
                ),
                torch.tensor([-1], dtype=torch.int64, device=self.device),
            ]
        )
        mapped_pool.register_mapping(
            weakref.proxy(self.full_to_hisparse_device_index_mapping)
        )

    def _compressed_lens(self, lens: torch.Tensor) -> torch.Tensor:
        return lens

    def _compressed_rows(self, logical_indices: torch.Tensor) -> torch.Tensor:
        return logical_indices

    def get_last_loc_compressed(self, last_locs: torch.Tensor):
        return last_locs

    def get_last_loc_hisparse_device(self, last_locs: torch.Tensor):
        return self.full_to_hisparse_device_index_mapping[
            self.get_last_loc_compressed(last_locs)
        ]

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,  # last_loc for full layers
        extend_num_tokens: int,
    ):
        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu
        )
        num_new_hisparse_pages = (
            num_new_pages
            if self.compress_ratio == 1
            else get_num_new_pages(
                seq_lens=self._compressed_lens(seq_lens_cpu),
                page_size=self.hisparse_page_size,
                prefix_lens=self._compressed_lens(prefix_lens_cpu),
            )
        )
        if (
            num_new_pages
            > self.logical_attn_allocator.available_size() // self.page_size
        ):
            return None
        if (
            num_new_hisparse_pages
            > self.hisparse_attn_allocator.available_size() // self.hisparse_page_size
        ):
            return None

        logical_indices = self.logical_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
        )
        assert logical_indices is not None, "Logical allocation failed in alloc_extend"

        mapped_rows = self._compressed_rows(logical_indices)
        hisparse_indices = self.hisparse_attn_allocator.alloc_extend(
            self._compressed_lens(prefix_lens),
            self._compressed_lens(prefix_lens_cpu),
            self._compressed_lens(seq_lens),
            self._compressed_lens(seq_lens_cpu),
            self.get_last_loc_hisparse_device(last_loc),
            len(mapped_rows),
            num_new_pages=num_new_hisparse_pages,
        )
        assert hisparse_indices is not None, (
            "Hisparse allocation failed in alloc_extend"
        )
        self.full_to_hisparse_device_index_mapping[mapped_rows] = hisparse_indices
        return logical_indices

    def free_hisparse(self, free_indices: torch.Tensor):
        mapped_rows = self._compressed_rows(free_indices)
        self.free_hisparse_indices(
            self.full_to_hisparse_device_index_mapping[mapped_rows]
        )
        self.full_to_hisparse_device_index_mapping[mapped_rows] = 0

    def alloc_logical_only(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ):
        """Allocate only logical indices without hisparse device indices."""
        return self.logical_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
        )

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,  # last_loc for full layers
    ):
        return self.logical_attn_allocator.alloc_decode(
            seq_lens, seq_lens_cpu, last_loc
        )

    def _extend_device_buffer(self, hisparse_indices: torch.Tensor, need_size: int):
        # page alignment, claiming the residual space for an incomplete page
        page_residual_length = len(hisparse_indices) % self.hisparse_page_size
        if page_residual_length != 0:
            hisparse_indices = torch.cat(
                [
                    hisparse_indices,
                    torch.arange(
                        hisparse_indices[-1] + 1,
                        hisparse_indices[-1]
                        + self.hisparse_page_size
                        - page_residual_length
                        + 1,
                        device=self.device,
                    ),
                ]
            )
        extra_indices = self.hisparse_attn_allocator.alloc(
            need_size - len(hisparse_indices)
        )
        assert extra_indices is not None, (
            "Hisparse allocation failed in alloc_device_buffer"
        )
        return torch.cat([hisparse_indices, extra_indices])

    def free_hisparse_indices(self, buffer_indices: torch.Tensor):
        # Page zero is the padding sink and is never owned by a request.
        self.hisparse_attn_allocator.free(
            buffer_indices[buffer_indices >= self.hisparse_page_size]
        )

    def clear(self):
        self.logical_attn_allocator.clear()
        self.hisparse_attn_allocator.clear()
        # Keep the trailing -1: it is what a last_loc of -1 translates to.
        self.full_to_hisparse_device_index_mapping[:-1].fill_(0)
        self.free_group = None
        self.full_free_group = []

    def free(self, free_index: torch.Tensor):
        self._free_rows(free_index, self.logical_attn_allocator.free, self.free_group)

    def free_full(self, free_index: torch.Tensor):
        self._free_rows(
            free_index, self.logical_attn_allocator.free_full, self.full_free_group
        )

    def _free_rows(self, free_index: torch.Tensor, logical_free, deferred):
        # The single place a logical row is freed, so its hisparse slots go with it.
        if free_index.numel() == 0:
            return
        if self.free_group is None:
            logical_free(free_index)
            self.free_hisparse(free_index)
        else:
            deferred.append(self._copy_for_free_group(free_index))

    def free_group_begin(self):
        super().free_group_begin()
        self.full_free_group = []

    def free_group_end(self):
        super().free_group_end()
        if self.full_free_group:
            full_free_group = self.full_free_group
            self.full_free_group = []
            self.free_full(torch.cat(full_free_group))


class HiSparseTokenToKVPoolAllocator(HiSparseAllocatorBase):
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kvcache: HiSparseDSATokenToKVPool | MiniMaxSparseKVPool,
        need_sort: bool,
        host_to_device_ratio: int = 2,
        logical_attn_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
    ):
        self._kvcache = kvcache
        self._size_full = size * host_to_device_ratio
        self._size_hisparse = size
        self.compress_ratio = 1
        self.dtype = dtype
        self.device = device
        self.page_size = page_size
        self.need_sort = need_sort
        self._spec_scratch_capacity = 0
        self._spec_device_buffer_size = 0

        paged_allocator_cls = (
            current_platform.get_paged_allocator_cls() or PagedTokenToKVPoolAllocator
        )
        # A caller-built logical allocator spans the same host-backed id space
        # and may keep window sub-pools beside it.
        self.logical_attn_allocator = logical_attn_allocator or paged_allocator_cls(
            self._size_full,
            self.page_size,
            self.dtype,
            self.device,
            kvcache,
            need_sort,
        )
        self._init_hisparse_device_side(
            kvcache, self._size_full, self.get_hisparse_kvcache()
        )

        self.free_pages = None
        self.release_pages = None
        self.free_group = None
        self.clear()

    def configure_spec_scratch(
        self, capacity: int, *, device_buffer_size: int = 0
    ) -> None:
        if any(
            size < 0 or size % self.page_size for size in (capacity, device_buffer_size)
        ):
            raise ValueError(
                "HiSparse spec scratch and device buffer sizes must be "
                f"non-negative multiples of page_size={self.page_size}."
            )
        self._spec_scratch_capacity = capacity
        self._spec_device_buffer_size = device_buffer_size if capacity else 0

    def request_slot_reserve(
        self, *, has_req_pool_slot: bool, prefill_tokens: int = 0
    ) -> int:
        paged_prefill = -(-prefill_tokens // self.page_size) * self.page_size
        # Prefill KV is reused by the persistent buffer. Charge only its
        # missing slots, including on chunks whose scratch was already allocated.
        buffer_reserve = max(self._spec_device_buffer_size - paged_prefill, 0)
        scratch_reserve = 0 if has_req_pool_slot else self._spec_scratch_capacity
        return buffer_reserve + scratch_reserve

    @property
    def size(self) -> int:
        return self._size_full

    @property
    def hisparse_page_size(self) -> int:
        return self.page_size

    def get_hisparse_kvcache(self) -> HiSparseDSATokenToKVPool | HiSparseMHAMainPool:
        from sglang.srt.mem_cache.memory_pool import (
            HybridLinearKVPool,
            MiniMaxSparseKVPool,
        )
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        if isinstance(self._kvcache, MiniMaxSparseKVPool):
            return self._kvcache.main_pool
        # A hybrid linear or sliding-window model keeps its DSA layers in a
        # dense full pool.
        if isinstance(self._kvcache, (HybridLinearKVPool, SWAKVPool)):
            return self._kvcache.full_kv_pool
        return self._kvcache

    def alloc(self, need_size: int):
        if self.page_size != 1:
            raise NotImplementedError(
                "HiSparse generic allocation is only supported for page_size=1. "
                "Use alloc_extend for paged allocation."
            )

        logical_indices = self.logical_attn_allocator.alloc(need_size)
        if logical_indices is None:
            return None

        hisparse_indices = self.hisparse_attn_allocator.alloc(need_size)
        if hisparse_indices is None:
            self.logical_attn_allocator.free(logical_indices)
            return None

        self.full_to_hisparse_device_index_mapping[logical_indices] = hisparse_indices
        return logical_indices

    def alloc_device_buffer(self, allocated_indices, need_size: int):
        assert need_size % self.page_size == 0
        # clear original reference and isolate the buffer from outside addressing, allocate new buffer if needed
        hisparse_indices = self.full_to_hisparse_device_index_mapping[allocated_indices]
        self.full_to_hisparse_device_index_mapping[allocated_indices] = 0
        # Zero means unmapped; after alloc_logical_only the mapping is all zeros.
        hisparse_indices = hisparse_indices[hisparse_indices > 0]
        if len(hisparse_indices) >= need_size:
            buffer_indices = hisparse_indices[:need_size]
            self.free_hisparse_indices(hisparse_indices[need_size:])
        else:
            buffer_indices = self._extend_device_buffer(hisparse_indices, need_size)
        return buffer_indices

    # No deferred frees: free() must clear the full-to-hisparse mapping at once.
    def free_group_begin(self):
        return

    def free_group_end(self):
        return

    def free(self, free_index: torch.Tensor):
        super().free(free_index)
        assert (
            self.logical_attn_allocator.available_size()
            <= self.logical_attn_allocator.size
        )
        assert (
            self.hisparse_attn_allocator.available_size()
            <= self.hisparse_attn_allocator.size
        )


class HiSparseSWATokenToKVPoolAllocator(HiSparseTokenToKVPoolAllocator):
    """HiSparse over a full / sliding-window pool.

    The full sub-pool's ids span the host-backed logical space, of which each
    request keeps only a device buffer; the window sub-pool stays wholly on the
    device behind ``logical_attn_allocator``'s window side.
    """

    @property
    def has_window_pool(self) -> bool:
        return True

    def __init__(
        self,
        logical_attn_allocator: SWATokenToKVPoolAllocator,
        *,
        size: int,
        host_to_device_ratio: int,
    ):
        assert logical_attn_allocator.size_full == size * host_to_device_ratio, (
            "the logical full side must span the host-backed id space: "
            f"{logical_attn_allocator.size_full} != {size} * {host_to_device_ratio}"
        )
        assert not logical_attn_allocator.swa_req_ring
        super().__init__(
            size,
            page_size=logical_attn_allocator.page_size,
            dtype=logical_attn_allocator.dtype,
            device=logical_attn_allocator.device,
            kvcache=logical_attn_allocator.get_kvcache(),
            need_sort=logical_attn_allocator.need_sort,
            host_to_device_ratio=host_to_device_ratio,
            logical_attn_allocator=logical_attn_allocator,
        )

    @property
    def size(self) -> int:
        return self.logical_attn_allocator.size

    @property
    def size_swa(self) -> int:
        return self.logical_attn_allocator.size_swa

    @property
    def swa_req_ring(self) -> bool:
        return False

    @property
    def full_attn_allocator(self):
        return self.logical_attn_allocator.full_attn_allocator

    @property
    def swa_attn_allocator(self):
        return self.logical_attn_allocator.swa_attn_allocator

    @property
    def full_to_swa_index_mapping(self) -> torch.Tensor:
        return self.logical_attn_allocator.full_to_swa_index_mapping

    def debug_print(self) -> str:
        return (
            self.logical_attn_allocator.debug_print()
            + f"#hisparse-available-size: {self.hisparse_attn_allocator.available_size()}, "
        )

    def full_available_size(self) -> int:
        return min(
            self.logical_attn_allocator.full_available_size(),
            self.hisparse_attn_allocator.available_size(),
        )

    def owner_available_size(self) -> int:
        """What the token pool can serve now: its full-attention side."""
        return self.full_available_size()

    def swa_available_size(self) -> int:
        return self.logical_attn_allocator.swa_available_size()

    def swa_capacity_and_available(self, *, full_capacity, swa_capacity):
        return (
            (full_capacity, self.full_available_size()),
            (swa_capacity, self.swa_available_size()),
        )

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        return SWAPrefillBudget(
            self, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

    def window_pool_names(self):
        return self.logical_attn_allocator.window_pool_names()

    def evict_to_free_tokens(self, tree_cache, num_tokens: int) -> None:
        self.logical_attn_allocator.evict_to_free_tokens(tree_cache, num_tokens)

    def id_spaces(self):
        return self.logical_attn_allocator.id_spaces()

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
        return self.logical_attn_allocator.translate_loc_from_full_to_swa(kv_indices)

    def translate_swa_indices_for_transfer(
        self, kv_indices: torch.Tensor
    ) -> torch.Tensor:
        return self.logical_attn_allocator.translate_swa_indices_for_transfer(
            kv_indices
        )

    def set_full_to_swa_mapping(
        self, full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        self.logical_attn_allocator.set_full_to_swa_mapping(full_indices, swa_indices)

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        self.logical_attn_allocator.clear_full_to_swa_mapping(full_indices)

    def alloc_extend_swa_tail(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        swa_tail_len: int,
    ):
        """The direct-to-host receive: logical full ids for the whole extend and
        window rows for its tail, with no device-buffer slots."""
        return self.logical_attn_allocator.alloc_extend_swa_tail(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=extend_num_tokens,
            swa_tail_len=swa_tail_len,
        )

    def free_swa(self, free_index: torch.Tensor):
        self.logical_attn_allocator.free_swa(free_index)

    def free_swa_segment(self, free_index: torch.Tensor, *, start_pos: int):
        self.logical_attn_allocator.free_swa_segment(free_index, start_pos=start_pos)

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        self.logical_attn_allocator.free_segment(free_index, start_pos=start_pos)
        self.free_hisparse(free_index)

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        self.logical_attn_allocator.free_full_segment(free_index, start_pos=start_pos)
        self.free_hisparse(free_index)

    def resize(self, config) -> None:
        raise NotImplementedError(
            "HiSparse sizes its pools at startup; post-capture resize is unsupported."
        )


class DeepSeekV4HiSparseTokenToKVPoolAllocator(HiSparseAllocatorBase):
    @property
    def has_window_pool(self) -> bool:
        # Wraps an SWA allocator and exposes its full interface.
        return True

    def __init__(
        self,
        logical_attn_allocator: BaseTokenToKVPoolAllocator,
    ):
        assert isinstance(logical_attn_allocator._kvcache, DeepSeekV4TokenToKVPool)
        assert isinstance(
            logical_attn_allocator._kvcache.c4_kv_pool, HiSparseC4DevicePool
        )
        self.compress_ratio = 4
        assert logical_attn_allocator.page_size > 1

        self.hisparse_kvcache = logical_attn_allocator._kvcache.c4_kv_pool
        self._size_full = logical_attn_allocator.size_full
        self._size_hisparse = self.hisparse_kvcache.size

        self.dtype = self.hisparse_kvcache.dtype
        self.device = self.hisparse_kvcache.device
        # Keep the public page_size as the logical DSV4 full/SWA page size.
        # C4 HiSparse allocation/device-buffer code must use the compressed page size.
        self.page_size = logical_attn_allocator.page_size
        self.hisparse_page_size = self.hisparse_kvcache.page_size

        self.logical_attn_allocator = logical_attn_allocator
        self._kvcache = logical_attn_allocator._kvcache
        self.need_sort = logical_attn_allocator.need_sort
        self._init_hisparse_device_side(
            self.hisparse_kvcache,
            self._kvcache.c4_logical_size,
            self.hisparse_kvcache,
        )

        self.free_pages = None
        self.release_pages = None
        self.free_group = None
        self.full_free_group = []
        self.clear()

    @property
    def size(self) -> int:
        return self.logical_attn_allocator.size

    @property
    def size_swa(self) -> int:
        return self.logical_attn_allocator.size_swa

    @property
    def full_to_swa_index_mapping(self):
        return self.logical_attn_allocator.full_to_swa_index_mapping

    def debug_print(self) -> str:
        msg = self.logical_attn_allocator.debug_print()
        msg += (
            f"#hisparse-available-size: "
            f"{self.hisparse_attn_allocator.available_size()}, "
        )
        return msg

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
        return self.logical_attn_allocator.translate_loc_from_full_to_swa(kv_indices)

    def get_hisparse_kvcache(self) -> HiSparseC4DevicePool:
        return self.hisparse_kvcache

    def translate_swa_indices_for_transfer(
        self, kv_indices: torch.Tensor
    ) -> torch.Tensor:
        return self.logical_attn_allocator.translate_swa_indices_for_transfer(
            kv_indices
        )

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        # Use this wrapper's capacity, which also includes the compressed pool.
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        return SWAPrefillBudget(
            self, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

    def swa_capacity_and_available(self, *, full_capacity, swa_capacity):
        return (
            (full_capacity, self.full_available_size()),
            (swa_capacity, self.swa_available_size()),
        )

    def owner_available_size(self):
        """What the token pool can serve now: its full-attention side."""
        return self.full_available_size()

    def full_available_size(self):
        return min(
            self.logical_attn_allocator.full_available_size(),
            self.hisparse_attn_allocator.available_size() * self.compress_ratio,
        )

    def swa_available_size(self):
        return self.logical_attn_allocator.swa_available_size()

    def window_pool_names(self):
        return self.logical_attn_allocator.window_pool_names()

    def free_swa(self, free_indices: torch.Tensor):
        self.logical_attn_allocator.free_swa(free_indices)

    def free_swa_segment(self, free_indices: torch.Tensor, *, start_pos: int):
        self.logical_attn_allocator.free_swa_segment(free_indices, start_pos=start_pos)

    def alloc(self, need_size: int):
        raise NotImplementedError(
            "DeepSeek V4 HiSparse allocator does not support direct token allocation; "
            "use alloc_extend or alloc_decode instead."
        )

    def alloc_extend_swa_tail(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        swa_tail_len: int,
    ):
        return self.logical_attn_allocator.alloc_extend_swa_tail(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=extend_num_tokens,
            swa_tail_len=swa_tail_len,
        )

    def alloc_device_buffer(self, allocated_indices, need_size: int):
        assert need_size % self.hisparse_page_size == 0
        hisparse_indices = self.full_to_hisparse_device_index_mapping[allocated_indices]
        self.full_to_hisparse_device_index_mapping[allocated_indices] = 0
        hisparse_indices = hisparse_indices[hisparse_indices > 0]

        device_buffer_size = need_size - self.hisparse_page_size
        P = len(hisparse_indices)
        if P > device_buffer_size + 1:
            newest_src = hisparse_indices[P - 1].clone()
            old_at_dbs = hisparse_indices[device_buffer_size].clone()
            hisparse_indices[device_buffer_size] = newest_src
            hisparse_indices[P - 1] = old_at_dbs

        if len(hisparse_indices) >= need_size:
            buffer_indices = hisparse_indices[:need_size]
            surplus = hisparse_indices[need_size:]
            if surplus.numel() > 0:
                buffer_pages = torch.unique(buffer_indices // self.hisparse_page_size)
                surplus_pages = torch.unique(surplus // self.hisparse_page_size)
                pure_surplus = surplus_pages[~torch.isin(surplus_pages, buffer_pages)]
                if pure_surplus.numel() > 0:
                    self.hisparse_attn_allocator.free(
                        pure_surplus * self.hisparse_page_size
                    )
        else:
            buffer_indices = self._extend_device_buffer(hisparse_indices, need_size)
        return buffer_indices

    def get_last_loc_compressed(self, last_locs: torch.Tensor):
        # Last complete C4 block of a prefix of last_loc + 1 tokens; -1 stays -1.
        return (last_locs - (self.compress_ratio - 1)) // self.compress_ratio

    def _compressed_lens(self, lens: torch.Tensor) -> torch.Tensor:
        return lens // self.compress_ratio

    def _compressed_rows(self, logical_indices: torch.Tensor) -> torch.Tensor:
        return self.hisparse_kvcache.translate_loc_from_full_to_compressed(
            logical_indices
        )
