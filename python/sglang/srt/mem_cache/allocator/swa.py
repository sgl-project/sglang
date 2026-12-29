import logging
from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.ops.memory.allocator import get_and_clear_swa_pages
from sglang.srt.hardware_backend.npu.ring_swa import ring_regions_of
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_npu
from sglang.srt.utils.device import async_h2d
from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect

logger = logging.getLogger(__name__)

_is_npu = is_npu()

if _is_npu:
    from sgl_kernel_npu.operators.mem_cache import scatter_nd_update_

    from sglang.srt.hardware_backend.npu.allocator_npu import (
        NPUPagedTokenToKVPoolAllocator,
    )


# free_swa releases whatever the mapping points at, so an entry that reads as the
# padding slot would push slot 0 into the SWA free list and hand it out twice.
_SWA_PEER_MAPPED = Invariant("swa.peer_mapped", Bucket.FATAL_UNCONTAINABLE, IsTrue())
# free_full leaves the mapping alone, so a live entry would strand its SWA peer.
_SWA_PEER_RELEASED = Invariant("swa.peer_released", Bucket.GUARD, IsTrue())


class SWATokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Allocator for SWA hybrid KV cache."""

    # Per-request SWA ring (BaseSWAKVPool.swa_req_ring_size). Class default so
    # subclasses that bypass this __init__ read False.
    _swa_req_ring = False

    @property
    def has_window_pool(self) -> bool:
        return True

    def __init__(
        self,
        size: int,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: BaseSWAKVPool,
        need_sort: bool,
        req_to_token_pool=None,
    ):
        assert isinstance(kvcache, BaseSWAKVPool)
        self._size_full = size
        self._size_swa = size_swa
        self.dtype = dtype
        self.device = device
        self.page_size = page_size

        full_kv_pool = getattr(kvcache, "full_kv_pool", None)
        swa_kv_pool = getattr(kvcache, "swa_kv_pool", None)

        if page_size == 1:
            self.full_attn_allocator = TokenToKVPoolAllocator(
                size,
                dtype,
                device,
                full_kv_pool,
                need_sort,
            )
            self.swa_attn_allocator = TokenToKVPoolAllocator(
                size_swa,
                dtype,
                device,
                swa_kv_pool,
                need_sort,
            )
        else:
            platform_allocator_cls = current_platform.get_paged_allocator_cls()
            if platform_allocator_cls is not None:
                PagedTokenToKVPoolAllocatorClass = platform_allocator_cls
            elif _is_npu:
                PagedTokenToKVPoolAllocatorClass = NPUPagedTokenToKVPoolAllocator
            else:
                PagedTokenToKVPoolAllocatorClass = PagedTokenToKVPoolAllocator
            self.full_attn_allocator = PagedTokenToKVPoolAllocatorClass(
                size,
                page_size,
                dtype,
                device,
                full_kv_pool,
                need_sort,
            )
            self.swa_attn_allocator = PagedTokenToKVPoolAllocatorClass(
                size_swa,
                page_size,
                dtype,
                device,
                swa_kv_pool,
                need_sort,
            )
        # Trailing -1: a last_loc of -1 (no prefix) indexes it, so alloc_extend and
        # alloc_decode see -1 on the SWA side as well.
        self.full_to_swa_index_mapping = torch.cat(
            [
                torch.zeros(
                    size + self.page_size,
                    dtype=torch.int64,
                    device=device,
                ),
                torch.tensor([-1], dtype=torch.int64, device=device),
            ]
        )

        self.need_sort = need_sort
        self.free_pages = None
        self.release_pages = None
        self.free_group = None
        self.swa_free_group = []
        self.swa_page_ids_group = []

        self._kvcache = kvcache

        # Per-request SWA ring: the paged SWA indices built here are unused and
        # SWA capacity is bounded by req slots, not tokens.
        ring_size = kvcache.swa_req_ring_size
        self._swa_req_ring = ring_size is not None
        self._req_to_token_pool = req_to_token_pool
        if self._swa_req_ring:
            assert req_to_token_pool is not None, (
                "per-request SWA ring: capacity is counted in req slots"
            )
            self._swa_ring_cost = (
                (ring_size + self.page_size - 1) // self.page_size
            ) * self.page_size
            # Total SWA capacity is every req slot's ring; all slots are free here.
            self._size_swa = req_to_token_pool.available_size() * self._swa_ring_cost
            logger.info(
                "SWA per-request ring accounting enabled: "
                f"ring_size={ring_size}, ring_cost_tokens={self._swa_ring_cost}, "
                f"size_swa={self._size_swa} (paged size_swa={size_swa} bypassed)"
            )
        else:
            self._swa_ring_cost = 0

        self.clear()
        self._kvcache.register_mapping(self.full_to_swa_index_mapping)
        self._warmup_swa_page_free_kernel()

        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        self.supports_fused_decode_write = (
            type(self) is SWATokenToKVPoolAllocator
            and not self._swa_req_ring
            and self.full_attn_allocator.supports_fused_decode_write
            and self.swa_attn_allocator.supports_fused_decode_write
            and getattr(type(kvcache), "translate_loc_from_full_to_swa", None)
            is SWAKVPool.translate_loc_from_full_to_swa
        )

    def _warmup_swa_page_free_kernel(self) -> None:
        """Compile the segment-free kernel now, not on the scheduler thread
        mid-serving: req_to_token rows (int32) and radix-tree values (int64)
        each need their own specialization."""
        if self._swa_req_ring or _is_npu or not self.full_to_swa_index_mapping.is_cuda:
            return
        for dtype in (torch.int32, torch.int64):
            # Slot 0 is the padding page, which maps to 0, so clearing it is a no-op.
            get_and_clear_swa_pages(
                torch.zeros(1, dtype=dtype, device=self.device),
                self.full_to_swa_index_mapping,
                self.page_size,
                check_page_mappings=self.page_size > 1
                and self.swa_attn_allocator.debug_mode,
            )

    @property
    def swa_req_ring(self) -> bool:
        return self._swa_req_ring

    @property
    def frees_follow_forward_stream(self) -> bool:
        # A subclass can add pools or reuse paths, so it answers for itself.
        return (
            type(self) is SWATokenToKVPoolAllocator and self._members_follow_forward()
        )

    @property
    def frees_act_at_once(self) -> bool:
        return (
            self.full_attn_allocator.frees_act_at_once
            or self.swa_attn_allocator.frees_act_at_once
        )

    def _members_follow_forward(self) -> bool:
        """Whether both pools free behind the forward stream, with no request ring."""
        return (
            not self._swa_req_ring
            and self.full_attn_allocator.frees_follow_forward_stream
            and self.swa_attn_allocator.frees_follow_forward_stream
        )

    @property
    def swa_ring_cost_tokens(self) -> int:
        return self._swa_ring_cost

    def available_size(self):
        if self._swa_req_ring:
            # The SWA ring is pre-allocated per slot and reused by decode, so it
            # never constrains token growth; full attention is the real limiter.
            return self.full_attn_allocator.available_size()
        return min(
            self.full_attn_allocator.available_size(),
            self.swa_attn_allocator.available_size(),
        )

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        return SWAPrefillBudget(
            self, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

    def window_pool_names(self):
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        return (BaseSWAKVPool.WINDOW_SUB_POOL,)

    def reclaim_for_prealloc(self, tree_cache, demand) -> str | None:
        """Free room for a decode-node preallocation; None means it is ready.

        Returns a description of the shortfall when it cannot be met, for the
        caller to attach to whichever request it was admitting. Reclaims the
        sliding-window side, then the full side, whose evictable pages a decode
        radix cache also credits to the caller's budget. State slots live in a
        pool of their own, priced by the caller's state check.
        """
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        (swa_tokens,) = demand.checked(self.window_pool_names()).window_tokens.values()
        available = self.swa_available_size()
        if available < swa_tokens:
            tree_cache.evict_for_alloc(
                KVDemand(
                    window_tokens=dict.fromkeys(self.window_pool_names(), swa_tokens)
                )
            )
            available = self.swa_available_size()
        if available < swa_tokens:
            return (
                f"SWA eviction insufficient: needed={swa_tokens}, available={available}"
            )
        return super().reclaim_for_prealloc(tree_cache, demand)

    def swa_capacity_and_available(self, *, full_capacity, swa_capacity):
        return (
            (full_capacity, self.full_available_size()),
            (swa_capacity, self.swa_available_size()),
        )

    def evict_to_free_tokens(self, tree_cache, num_tokens: int) -> None:
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        if tree_cache is None or not tree_cache.supports_prefix_sharing():
            return
        if (
            self.full_available_size() < num_tokens
            or self.swa_available_size() < num_tokens
        ):
            tree_cache.evict_for_alloc(KVDemand.same_tokens(self, num_tokens))

    def owner_available_size(self):
        """What the token pool can serve now: its full-attention side."""
        return self.full_available_size()

    def full_available_size(self):
        return self.full_attn_allocator.available_size()

    def swa_available_size(self):
        if self._swa_req_ring:
            # Ring-based availability: free request slots * per-slot ring cost.
            return self._req_to_token_pool.available_size() * self._swa_ring_cost
        return self.swa_attn_allocator.available_size()

    @property
    def size(self):
        return min(self._size_full, self._size_swa)

    @property
    def size_swa(self):
        return self._size_swa

    @property
    def size_full(self):
        return self._size_full

    @property
    def sub_allocators(self) -> tuple:
        return (self.full_attn_allocator, self.swa_attn_allocator)

    _device_full_to_swa: Optional[torch.Tensor] = None

    def supports_host_index_bookkeeping(self) -> bool:
        return (
            type(self) is SWATokenToKVPoolAllocator
            and not self._swa_req_ring
            and all(a.supports_host_index_bookkeeping() for a in self.sub_allocators)
        )

    def _enable_host_indices(self) -> None:
        for allocator in self.sub_allocators:
            if allocator.available_size() != allocator.num_pages * allocator.page_size:
                raise RuntimeError("host indices must be enabled on a fresh allocator")
        for allocator in self.sub_allocators:
            allocator._enable_host_indices()
        device_mapping = self.full_to_swa_index_mapping
        host_mapping = torch.zeros(device_mapping.shape, dtype=device_mapping.dtype)
        host_mapping[-1] = -1
        self._device_full_to_swa = device_mapping
        self.full_to_swa_index_mapping = host_mapping
        self.host_indices = True
        self.supports_fused_decode_write = False

    def _write_full_to_swa_host(
        self, full_indices: torch.Tensor, swa_values: torch.Tensor
    ) -> None:
        if full_indices.numel() == 0:
            return
        full_indices = full_indices.cpu().to(torch.int64)
        swa_values = swa_values.cpu().to(self.full_to_swa_index_mapping.dtype)
        if self._device_full_to_swa is not None:
            from sglang.srt.utils.device import async_h2d_tensor

            device = self._device_full_to_swa.device
            device_indices = async_h2d_tensor(full_indices, device)
            device_values = async_h2d_tensor(swa_values, device)
            self._device_full_to_swa[device_indices] = device_values
        self.full_to_swa_index_mapping[full_indices] = swa_values

    def rehome_full_to_swa_mapping(
        self, kept_indices: torch.Tensor, incoming_indices: torch.Tensor
    ) -> torch.Tensor:
        """Rebind ``kept_indices`` onto ``incoming_indices``'s SWA rows and
        clear ``incoming_indices`` in one mirrored update."""
        window_ids = self.translate_swa_indices_for_transfer(incoming_indices).to(
            torch.int64
        )
        if kept_indices.numel() == 0 and incoming_indices.numel() == 0:
            return window_ids
        if self.host_indices:
            kept = kept_indices.cpu().to(torch.int64)
            incoming = incoming_indices.cpu().to(torch.int64)
            dtype = self.full_to_swa_index_mapping.dtype
            all_idx = torch.cat([incoming, kept])
            all_vals = torch.cat(
                [torch.zeros_like(incoming, dtype=dtype), window_ids.cpu().to(dtype)]
            )
            self._write_full_to_swa_host(all_idx, all_vals)
            return window_ids
        self.clear_full_to_swa_mapping(incoming_indices)
        self.set_full_to_swa_mapping(kept_indices, window_ids)
        return window_ids

    def debug_print(self) -> str:
        msg = ""
        msg += f"#swa-available-size: {self.swa_available_size()}, "
        msg += (
            f"#full-attn-available-size: {self.full_attn_allocator.available_size()}, "
        )
        return msg

    def get_kvcache(self):
        return self._kvcache

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
        if self.host_indices:
            return self.full_to_swa_index_mapping[kv_indices.cpu().to(torch.int64)]
        assert self._kvcache.full_to_swa_index_mapping is not None
        return self._kvcache.translate_loc_from_full_to_swa(kv_indices)

    def id_spaces(self) -> Dict[str, IdSpace]:
        """Full ids index the full sub-pool as they are; the window maps them."""
        return {
            IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, id(self))),
            IdSpaceKind.SLIDING_WINDOW: IdSpace(
                key=(IdSpaceKind.SLIDING_WINDOW, id(self)),
                write=self.translate_loc_from_full_to_swa,
            ),
        }

    def translate_swa_indices_for_transfer(
        self, kv_indices: torch.Tensor
    ) -> torch.Tensor:
        """Map full-pool token ids to SWA-buffer token ids for PD transfer."""
        return self.translate_loc_from_full_to_swa(kv_indices)

    def alloc(self, need_size: int):
        assert self.page_size == 1
        if need_size > self.full_attn_allocator.available_size():
            return None
        if need_size > self.swa_attn_allocator.available_size():
            return None

        alloc_full_indices = self.full_attn_allocator.alloc(need_size)
        alloc_swa_indices = self.swa_attn_allocator.alloc(need_size)
        assert alloc_full_indices is not None
        assert alloc_swa_indices is not None

        self.set_full_to_swa_mapping(alloc_full_indices, alloc_swa_indices)
        return alloc_full_indices

    def new_pages_available(self, num_full_pages: int, num_swa_pages: int) -> bool:
        full_ok = (
            num_full_pages
            <= self.full_attn_allocator.available_size() // self.page_size
        )
        if self._swa_req_ring:
            # SWA ring rows are pre-allocated per slot; no per-token SWA paging.
            return full_ok
        return full_ok and (
            num_swa_pages <= self.swa_attn_allocator.available_size() // self.page_size
        )

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,  # last_loc for full layers
        extend_num_tokens: int,
    ):
        assert self.page_size > 1

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu
        )
        if not self.new_pages_available(num_new_pages, num_new_pages):
            return None

        if self._swa_req_ring:
            # Ring mode pages full KV only; full_to_swa_index_mapping stays unwritten.
            return self.full_attn_allocator.alloc_extend(
                prefix_lens,
                prefix_lens_cpu,
                seq_lens,
                seq_lens_cpu,
                last_loc,
                extend_num_tokens,
                num_new_pages=num_new_pages,
            )

        swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)

        alloc_full_indices = self.full_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            num_new_pages=num_new_pages,
        )
        alloc_swa_indices = self.swa_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            swa_last_loc,
            extend_num_tokens,
            num_new_pages=num_new_pages,
        )
        assert alloc_full_indices is not None
        assert alloc_swa_indices is not None

        self.set_full_to_swa_mapping(alloc_full_indices, alloc_swa_indices)

        return alloc_full_indices

    def alloc_extend_swa_tail(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,  # last_loc for full layers
        extend_num_tokens: int,
        swa_tail_len: int,
    ):
        """Allocate full KV for the whole extend and SWA KV only for the tail."""
        assert self.page_size > 1
        assert len(seq_lens_cpu) == 1, "SWA tail allocation currently supports bs=1"
        assert len(prefix_lens_cpu) == 1
        assert 0 <= swa_tail_len <= extend_num_tokens

        num_full_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu
        )
        num_swa_pages = (swa_tail_len + self.page_size - 1) // self.page_size
        if not self.new_pages_available(num_full_pages, num_swa_pages):
            return None

        if self._swa_req_ring:
            # See alloc_extend: full KV only.
            return self.full_attn_allocator.alloc_extend(
                prefix_lens,
                prefix_lens_cpu,
                seq_lens,
                seq_lens_cpu,
                last_loc,
                extend_num_tokens,
                num_new_pages=num_full_pages,
            )

        alloc_full_indices = self.full_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            num_new_pages=num_full_pages,
        )
        assert alloc_full_indices is not None

        if swa_tail_len == 0:
            return alloc_full_indices

        device = self.device
        swa_prefix_lens = torch.zeros((1,), dtype=torch.int64, device=device)
        swa_prefix_lens_cpu = torch.zeros((1,), dtype=torch.int64)
        swa_seq_lens = async_h2d([swa_tail_len], dtype=torch.int64, device=device)
        swa_seq_lens_cpu = torch.tensor([swa_tail_len], dtype=torch.int64)
        swa_last_loc = async_h2d([-1], dtype=torch.int64, device=device)

        alloc_swa_indices = self.swa_attn_allocator.alloc_extend(
            swa_prefix_lens,
            swa_prefix_lens_cpu,
            swa_seq_lens,
            swa_seq_lens_cpu,
            swa_last_loc,
            swa_tail_len,
            num_new_pages=num_swa_pages,
        )
        assert alloc_swa_indices is not None

        self.set_full_to_swa_mapping(
            alloc_full_indices[-swa_tail_len:], alloc_swa_indices
        )
        if swa_tail_len < extend_num_tokens:
            self.clear_full_to_swa_mapping(alloc_full_indices[:-swa_tail_len])
        return alloc_full_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: Optional[torch.Tensor],  # last_loc for full layers
        req_to_token_write: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        assert self.page_size > 1
        if req_to_token_write is not None:
            return self.full_attn_allocator.alloc_decode(
                seq_lens,
                seq_lens_cpu,
                None,
                req_to_token_write=req_to_token_write,
                swa=(self.swa_attn_allocator, self.full_to_swa_index_mapping),
            )
        if self._swa_req_ring:
            # See alloc_extend: slot-addressed ring, so full-attention KV only.
            return self.full_attn_allocator.alloc_decode(
                seq_lens, seq_lens_cpu, last_loc
            )

        swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)

        alloc_full_indices = self.full_attn_allocator.alloc_decode(
            seq_lens, seq_lens_cpu, last_loc
        )
        alloc_swa_indices = self.swa_attn_allocator.alloc_decode(
            seq_lens, seq_lens_cpu, swa_last_loc
        )

        if alloc_full_indices is None or alloc_swa_indices is None:
            new_page_mask = (seq_lens_cpu - 1) % self.page_size == 0
            if new_page_mask.any():
                if alloc_full_indices is not None:
                    self.full_attn_allocator.free(
                        alloc_full_indices[
                            new_page_mask.to(alloc_full_indices.device)
                        ]
                    )
                if alloc_swa_indices is not None:
                    self.swa_attn_allocator.free(
                        alloc_swa_indices[
                            new_page_mask.to(alloc_swa_indices.device)
                        ]
                    )
            return None

        if self.host_indices:
            self.set_full_to_swa_mapping(alloc_full_indices, alloc_swa_indices)
        elif _is_npu:
            indices_2d = alloc_full_indices.to(torch.int64).unsqueeze(-1)
            scatter_nd_update_(
                self.full_to_swa_index_mapping,
                indices_2d,
                alloc_swa_indices.to(torch.int64),
            )
        else:
            self.full_to_swa_index_mapping[alloc_full_indices] = alloc_swa_indices

        return alloc_full_indices

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        # NOTE: the API is not idempotent.
        # SWA first: it reads the mapping, and a cache action later in this group
        # can re-point free_index at a different SWA slot.
        self.free_swa(free_index)
        self.free_full(free_index)

    def set_full_to_swa_mapping(
        self, full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        if full_indices.numel() == 0:
            return
        assert full_indices.numel() == swa_indices.numel()
        if self.host_indices:
            self._write_full_to_swa_host(full_indices, swa_indices)
            return
        full_indices = full_indices.to(torch.int64)
        swa_indices = swa_indices.to(self.full_to_swa_index_mapping.dtype)
        self.full_to_swa_index_mapping[full_indices] = swa_indices

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        if full_indices.numel() == 0:
            return
        if self.host_indices:
            zeros = torch.zeros(
                full_indices.shape, dtype=self.full_to_swa_index_mapping.dtype
            )
            self._write_full_to_swa_host(full_indices, zeros)
            return
        full_indices = full_indices.to(torch.int64)
        if _is_npu:
            # NPU: aclnnIndexFill is unoptimized; direct assignment avoids the overhead.
            self.full_to_swa_index_mapping[full_indices] = 0
        else:
            # CUDA: index_fill_ passes the 0 as a kernel argument; mapping[idx] = 0
            # copies a host-resident scalar and blocks until the stream drains.
            self.full_to_swa_index_mapping.index_fill_(0, full_indices, 0)

    def free_swa(self, free_index: torch.Tensor):
        """Release the SWA peers of an arbitrary slot set and clear their mapping.
        No-op for a per-request ring, which owns no paged SWA peers. Otherwise
        synchronizes at page_size > 1; kv-row segments use free_swa_segment()."""
        if self._swa_req_ring or free_index.numel() == 0:
            return

        if self.page_size == 1:
            self._free_swa_pages(free_index, start_pos=0)
            return

        # The expansion gathers slots this caller never allocated, which read as
        # the padding slot; `_release_swa` filters them once per group.
        mapping_indices = self._expand_to_full_pages(free_index)
        swa_indices = self.full_to_swa_index_mapping[mapping_indices]
        self.clear_full_to_swa_mapping(mapping_indices)

        if self.free_group is not None:
            # Resolve ownership now. A cache action later in this group may
            # install a new mapping for the same full index.
            self.swa_free_group.append(swa_indices)
            return

        self._release_swa(swa_indices)

    def free_swa_segment(self, free_index: torch.Tensor, *, start_pos: int):
        """free_swa() for a kv-row segment; same start-alignment contract as
        free_segment(), and fixed-shape at every page size. No-op for a
        per-request ring, as in free_swa()."""
        if self._swa_req_ring or free_index.numel() == 0:
            return
        self._free_swa_pages(free_index, start_pos=start_pos)

    def _free_swa_pages(self, free_index: torch.Tensor, start_pos: int):
        ps = self.page_size
        assert start_pos % ps == 0, f"segment start {start_pos} is not page-aligned"
        full_page_representatives = free_index[::ps]
        # torch_npu's transfer_to_npu aliases Tensor.is_cuda to Tensor.is_npu.
        if not _is_npu and free_index.is_cuda:
            swa_pages = self._free_swa_pages_cuda(full_page_representatives)
        else:
            swa_pages = self._free_swa_pages_none_cuda(full_page_representatives)

        if self._swa_req_ring:
            # Ring slots are owned by the req slot, never lent by the paged
            # allocator; returning them over-credits its available_size().
            return

        if self.free_group is not None:
            # Resolve ownership now, as above.
            self.swa_page_ids_group.append(swa_pages)
            return

        self.swa_attn_allocator.free_page_ids(swa_pages)
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def _free_swa_pages_none_cuda(
        self, full_page_representatives: torch.Tensor
    ) -> torch.Tensor:
        ps = self.page_size
        swa_tokens = self.full_to_swa_index_mapping[full_page_representatives]
        expect(_SWA_PEER_MAPPED, swa_tokens > 0, msg="caller wants free_full")

        if ps == 1:
            swa_pages = swa_tokens
            mapping_indices = full_page_representatives
        else:
            swa_pages = swa_tokens // ps
            # Both pools page in step (alloc_extend / alloc_decode drive them
            # with one seq_lens), so a rep's peer page is the whole peer page.
            mapping_indices = self._expand_to_full_pages(full_page_representatives)
            if self.swa_attn_allocator.debug_mode:
                ref = self.full_to_swa_index_mapping[mapping_indices].cpu()
                assert torch.equal(
                    torch.sort(swa_pages.cpu())[0],
                    torch.unique(ref[ref > 0] // ps),
                ), "swa pages do not match the mapped pages"

        self.clear_full_to_swa_mapping(mapping_indices)
        return swa_pages

    def _free_swa_pages_cuda(
        self, full_page_representatives: torch.Tensor
    ) -> torch.Tensor:
        ps = self.page_size
        check_page_mappings = ps > 1 and self.swa_attn_allocator.debug_mode
        swa_pages, peers_mapped, page_mappings_valid = get_and_clear_swa_pages(
            full_page_representatives,
            self.full_to_swa_index_mapping,
            ps,
            check_page_mappings=check_page_mappings,
        )
        expect(_SWA_PEER_MAPPED, peers_mapped, msg="caller wants free_full")
        if check_page_mappings:
            assert page_mappings_valid is not None
            # JIT checks within pages; sorting catches duplicate SWA pages.
            sorted_swa_pages = torch.sort(swa_pages).values
            assert torch.all(page_mappings_valid) & torch.all(
                sorted_swa_pages[1:] != sorted_swa_pages[:-1]
            ), "swa pages do not match the mapped pages"
        return swa_pages

    def _release_swa(self, swa_indices: torch.Tensor):
        if self.page_size > 1:
            # Set-shaped frees only (see free_swa): drop the padding-slot entries
            # the page expansion picked up.
            swa_indices = swa_indices[swa_indices > 0]
        self.swa_attn_allocator.free(swa_indices)
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def free_full(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        # Checked at enqueue: a cache action later in this group may pair the
        # slot again, and that new peer is not this call's to judge.
        expect(
            _SWA_PEER_RELEASED,
            self.full_to_swa_index_mapping[free_index] == 0,
            msg="caller wants free",
        )
        self.full_attn_allocator.free(free_index)
        assert (
            self.full_attn_allocator.available_size() <= self.full_attn_allocator.size
        )

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        # SWA first, as in free(): it reads the mapping that a later cache
        # action in this group may re-point.
        self.free_swa_segment(free_index, start_pos=start_pos)
        self.full_attn_allocator.free_segment(free_index, start_pos=start_pos)

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        expect(
            _SWA_PEER_RELEASED,
            self.full_to_swa_index_mapping[free_index] == 0,
            msg="caller wants free_segment",
        )
        self.full_attn_allocator.free_segment(free_index, start_pos=start_pos)

    def free_group_begin(self):
        super().free_group_begin()
        self.swa_free_group = []
        self.swa_page_ids_group = []
        # No full-side pile here: the full allocator's own group defers those.
        self.full_attn_allocator.free_group_begin()

    def free_group_end(self):
        super().free_group_end()
        if self.swa_page_ids_group:
            swa_page_ids_group = self.swa_page_ids_group
            self.swa_page_ids_group = []
            if not self._swa_req_ring:
                self.swa_attn_allocator.free_page_ids(torch.cat(swa_page_ids_group))
        if self.swa_free_group:
            swa_free_group = self.swa_free_group
            self.swa_free_group = []
            self._release_swa(torch.cat(swa_free_group))
        self.full_attn_allocator.free_group_end()
        assert (
            self.full_attn_allocator.available_size() <= self.full_attn_allocator.size
        )
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def _expand_to_full_pages(self, indices: torch.Tensor) -> torch.Tensor:
        # Duplicates are kept: deduplicating would be a torch.unique whose
        # data-dependent output shape synchronizes the scheduler stream, and
        # every consumer ends in the paged free's own page dedup anyway.
        base = (indices // self.page_size) * self.page_size
        page_offsets = torch.arange(
            self.page_size, dtype=indices.dtype, device=indices.device
        )
        expanded = (base[:, None] + page_offsets[None, :]).reshape(-1)
        if self.swa_attn_allocator.debug_mode:
            # Reference unique on CPU: the expansion must cover exactly the
            # touched pages, on every caller's real input.
            got = torch.unique(expanded.cpu() // self.page_size)
            ref = torch.unique(indices.cpu() // self.page_size)
            assert torch.equal(got, ref), "expansion page set mismatch"
        return expanded

    def resize(self, config) -> None:
        size_full = int(config.full_max_total_num_tokens)
        size_swa = int(config.swa_max_total_num_tokens)
        self._size_full = size_full
        if not self._swa_req_ring:
            # Ring capacity follows the req slot count, not the token config.
            self._size_swa = size_swa
        for alloc, sz in (
            (self.full_attn_allocator, size_full),
            (self.swa_attn_allocator, size_swa),
        ):
            alloc.size = int(sz)
            if self.page_size > 1:
                alloc.num_pages = int(sz) // self.page_size
        self.clear()

    def clear(self):
        self.swa_attn_allocator.clear()
        self.full_attn_allocator.clear()
        # Note: the last item is -1, we don't clear it, see the comment in __init__
        self.full_to_swa_index_mapping[:-1].fill_(0)
        if self._device_full_to_swa is not None:
            self._device_full_to_swa[:-1].fill_(0)
        self.free_group = None
        self.swa_free_group = []
        self.swa_page_ids_group = []

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None, kv=None):
        return self._kvcache.get_cpu_copy(
            indices,
            mamba_indices=mamba_indices,
            req_pool_index=req_pool_index,
        )

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        return self._kvcache.load_cpu_copy(
            kv_cache_cpu,
            indices,
            mamba_indices=mamba_indices,
            req_pool_index=req_pool_index,
        )


class PureSWATokenToKVPoolAllocator(SWATokenToKVPoolAllocator):
    """Single-pool allocator for models whose every layer is sliding-window attention."""

    def __init__(
        self,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: BaseSWAKVPool,
        need_sort: bool,
        page_major: bool = False,
    ):
        assert isinstance(kvcache, BaseSWAKVPool)

        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self.need_sort = need_sort
        self.page_major = page_major
        self._size_full = self._size_swa = size_swa

        if page_size == 1:
            self.swa_attn_allocator = TokenToKVPoolAllocator(
                size_swa, dtype, device, kvcache.swa_kv_pool, need_sort
            )
        else:
            assert page_major and _is_npu, (
                "PureSWA page_size > 1 requires the Ascend page-major pool"
            )
            self.swa_attn_allocator = NPUPagedTokenToKVPoolAllocator(
                size_swa, page_size, dtype, device, kvcache.swa_kv_pool, need_sort
            )
        self.full_attn_allocator = self.swa_attn_allocator

        self.full_to_swa_index_mapping = torch.cat(
            [
                torch.arange(size_swa + page_size, dtype=torch.int64, device=device),
                torch.tensor([-1], dtype=torch.int64, device=device),
            ]
        )

        self.free_pages = None
        self.release_pages = None
        self.free_group = None

        self._kvcache = kvcache
        self.swa_attn_allocator.clear()
        self._kvcache.register_mapping(self.full_to_swa_index_mapping)

    def available_size(self):
        regions = ring_regions_of(self)
        if regions is not None:
            return regions.available_tokens()
        return self.swa_attn_allocator.available_size()

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        regions = ring_regions_of(self)
        if regions is not None:
            from sglang.srt.models.unlimited_ocr_support.ring_swa_budget import (
                UocrRingSWAPrefillBudget,
            )

            return UocrRingSWAPrefillBudget(
                self,
                tree_cache,
                num_mixed_decode_tokens=num_mixed_decode_tokens,
                all_swa=True,
            )

        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        return SWAPrefillBudget(
            self,
            tree_cache,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
            all_swa=True,
        )

    def owner_available_size(self):
        """What the token pool can serve now: its full-attention side."""
        return self.full_available_size()

    def full_available_size(self):
        regions = ring_regions_of(self)
        if regions is not None:
            return regions.available_tokens()
        return self.swa_attn_allocator.available_size()

    def swa_available_size(self):
        regions = ring_regions_of(self)
        if regions is not None:
            return regions.available_tokens()
        return self.swa_attn_allocator.available_size()

    def new_pages_available(self, num_full_pages: int, num_swa_pages: int) -> bool:
        regions = ring_regions_of(self)
        if regions is not None:
            return regions.can_fit_pages(max(num_full_pages, num_swa_pages))
        avail = self.swa_attn_allocator.available_size() // self.page_size
        return num_full_pages <= avail and num_swa_pages <= avail

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
        return kv_indices

    def set_full_to_swa_mapping(
        self, full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        # Registered with the KV pool and read by the attention kernels.
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator has no full->SWA mapping to rewrite"
        )

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator has no full->SWA mapping to clear"
        )

    def alloc(self, need_size: int):
        assert self.page_size == 1 or self.page_major
        return self.swa_attn_allocator.alloc(need_size)

    def alloc_extend(self, *args, **kwargs):
        if not self.page_major:
            raise NotImplementedError(
                "PureSWATokenToKVPoolAllocator does not support page_size > 1."
            )
        return self.swa_attn_allocator.alloc_extend(*args, **kwargs)

    def alloc_decode(self, *args, **kwargs):
        if not self.page_major:
            raise NotImplementedError(
                "PureSWATokenToKVPoolAllocator does not support page_size > 1."
            )
        return self.swa_attn_allocator.alloc_decode(*args, **kwargs)

    def alloc_extend_swa_tail(self, *args, **kwargs):
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator does not support page_size > 1."
        )

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        regions = ring_regions_of(self)
        if regions is not None:
            # The ring mode hands out per-request runs and never pops the page
            # free list, so release each touched run instead of individual slots.
            if self.free_group is not None:
                self.free_group.append(self._copy_for_free_group(free_index))
            else:
                regions.free_tokens(free_index)
            return
        if self.free_group is None:
            self.swa_attn_allocator.free(free_index[free_index > 0])
        else:
            self.free_group.append(self._copy_for_free_group(free_index))
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def free_swa(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        regions = ring_regions_of(self)
        if regions is not None:
            if self.free_group is not None:
                self.free_group.append(self._copy_for_free_group(free_index))
            else:
                regions.free_tokens(free_index)
            return
        if self.free_group is None:
            self.swa_attn_allocator.free(free_index[free_index > 0])
        else:
            self.free_group.append(self._copy_for_free_group(free_index))

    def free_swa_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        regions = ring_regions_of(self)
        if regions is not None:
            if start_pos == 0:
                if self.free_group is not None:
                    self.free_group.append(self._copy_for_free_group(free_index))
                else:
                    regions.free_run(int(free_index[0]))
            return
        self.free_swa(free_index)

    def free_full(self, free_index: torch.Tensor):
        # All-SWA models have no full-attention pool, so there is nothing to
        # release once the SWA side is gone.
        return

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        regions = ring_regions_of(self)
        if regions is not None:
            # A ring request owns one whole region; release it only when the
            # request's row is released from position 0, never on a partial
            # segment (over-allocation, window trimming, ...).
            if start_pos == 0:
                if self.free_group is not None:
                    self.free_group.append(self._copy_for_free_group(free_index))
                else:
                    regions.free_run(int(free_index[0]))
            return
        # Single pool: the parent's split into an SWA and a full half would
        # release the same slots twice.
        self.free(free_index)

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int):
        return

    # Not inherited: the SWA parent's hooks drive the SWA piles and the full
    # allocator's group, which this pure-SWA variant does not have.
    def free_group_begin(self):
        BaseTokenToKVPoolAllocator.free_group_begin(self)

    def free_group_end(self):
        pending, self.free_group = self.free_group, None
        if pending:
            self.free(torch.cat(pending))

    def clear(self):
        self.swa_attn_allocator.clear()
        self.free_group = None
        regions = ring_regions_of(self)
        if regions is not None:
            regions.reset()


def is_swa_req_ring(allocator) -> bool:
    return isinstance(allocator, SWATokenToKVPoolAllocator) and allocator.swa_req_ring
