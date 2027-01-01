from functools import cache
from inspect import signature
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.memory.allocator import alloc_extend_kernel
from sglang.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    alloc_extend_naive,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.utils import get_num_new_pages

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache


@cache
def _accepts_num_new_pages(alloc_extend_indices):
    return "num_new_pages" in signature(alloc_extend_indices).parameters


class NPUPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: "KVCache",
        need_sort: bool,
    ):
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        self.roundup = page_size - 1
        # Only fused target pools receive a budget during KV pool construction.
        plan = getattr(kvcache, "sparse_kv_budget_plan", None)
        self._shared_decode_pool = plan is not None and plan.shared_decode_pool

    def prealloc_ceiling_fits(self, demand: KVDemand) -> bool | None:
        if not self._shared_decode_pool:
            return super().prealloc_ceiling_fits(demand)
        # The Indexer K backing store includes a dummy page outside the allocator.
        return demand.full_tokens <= self.num_pages * self.page_size

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Optional[torch.Tensor],
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: Optional[int] = None,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        if num_new_pages is None:
            if seq_lens_cpu is not None and prefix_lens_cpu is not None:
                num_new_pages_item = get_num_new_pages(
                    seq_lens=seq_lens_cpu,
                    page_size=self.page_size,
                    prefix_lens=prefix_lens_cpu,
                )
            else:
                num_new_pages_tensor = (
                    (seq_lens + self.roundup) // self.page_size
                    - (prefix_lens + self.roundup) // self.page_size
                ).sum()
                num_new_pages_item = num_new_pages_tensor.item()
        else:
            num_new_pages_item = num_new_pages
        if num_new_pages_item > len(self.free_pages):
            self.merge_and_sort_free()

        if num_new_pages_item > len(self.free_pages):
            return None

        out_indices = torch.empty(
            (extend_num_tokens,), dtype=torch.int32, device=self.device
        )
        if extend_num_tokens == 0:
            return out_indices

        if getattr(self, "use_triton_kernels", True):
            from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

            args = (prefix_lens, seq_lens, last_loc, self.free_pages)
            if _accepts_num_new_pages(alloc_extend_indices):
                alloc_extend_indices(
                    *args,
                    self.page_size,
                    out_indices,
                    extend_num_tokens,
                    num_new_pages=num_new_pages_item,
                )
            else:
                # Older wheels specialize on the extension length and require power-of-two pages.
                alloc_extend_kernel[(prefix_lens.shape[0],)](
                    *args, out_indices, self.page_size, BLOCK_EXTEND=2048
                )
        else:
            alloc_extend_naive(
                prefix_lens,
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                self.page_size,
                self.device,
            )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = self.free_pages[num_new_pages_item:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )

        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_new_pages > len(self.free_pages):
            return None

        need_new_pages = (seq_lens % self.page_size == 1).int()
        end_new_pages = torch.cumsum(need_new_pages, 0)
        start_new_pages = end_new_pages - need_new_pages
        if num_new_pages == 0:
            out_indices = last_loc + 1
        else:
            start_new_pages = start_new_pages.clamp(max=num_new_pages - 1)
            out_indices = (last_loc + 1) * (1 - need_new_pages) + self.free_pages[
                start_new_pages
            ] * self.page_size * need_new_pages

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices.int()

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.free_group is None:
            device = free_index.device
            free_page_indices = torch.unique(free_index.cpu() // self.page_size)
            self._release_page_ids(free_page_indices.to(device))
        else:
            self.free_group.append(self._copy_for_free_group(free_index))

        if self.debug_mode:
            assert len(torch.unique(self.free_pages)) == len(self.free_pages)
