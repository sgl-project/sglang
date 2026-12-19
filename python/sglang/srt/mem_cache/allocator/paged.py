"""
Copyright 2025 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

from collections import deque
import os
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.memory.allocator import (
    alloc_decode_kernel,
    alloc_extend_kernel,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_hip

_is_hip = is_hip()
_M31_V17_FREE_PAGE_NO_FENCE = os.getenv("M31_V17_FREE_PAGE_NO_FENCE", "0") != "0"

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache


def alloc_extend_naive(
    prefix_lens,
    seq_lens,
    last_loc,
    free_pages,
    out_indices,
    page_size,
    device,
):
    extend_lens = seq_lens - prefix_lens
    end_pos = torch.cumsum(extend_lens, 0)
    start_pos = end_pos - extend_lens

    extend_num_tokens = out_indices.shape[0]
    if extend_num_tokens == 0:
        return

    j = torch.arange(extend_num_tokens, device=device, dtype=torch.int64)
    owner = torch.searchsorted(end_pos, j, right=True)
    local = j - start_pos[owner]
    last_loc_g = last_loc[owner]

    ceil_prefix = (prefix_lens + page_size - 1) // page_size * page_size
    floor_seq = seq_lens // page_size * page_size

    if free_pages.numel() == 0:
        # Only valid when no request needs a new page; nothing below indexes
        # the empty pool, so a short pool would silently return garbage.
        ceil_seq = (seq_lens + page_size - 1) // page_size * page_size
        assert torch.all(ceil_seq == ceil_prefix), (
            "alloc_extend_naive: free_pages is empty but the batch requires "
            "new pages; caller must ensure pool >= demand"
        )
        out_indices.copy_(last_loc_g + 1 + local)
        return

    num1 = torch.clamp(seq_lens, max=ceil_prefix) - prefix_lens
    done_after_1 = (prefix_lens + num1) == seq_lens
    num2 = torch.where(done_after_1, torch.zeros_like(num1), floor_seq - ceil_prefix)
    num3 = torch.where(done_after_1, torch.zeros_like(num1), seq_lens - floor_seq)

    full_pages = num2 // page_size
    need_extra_page = (num3 > 0).to(torch.int64)
    pages_per_req = full_pages + need_extra_page
    end_new_pages = torch.cumsum(pages_per_req, 0)
    start_new_pages = end_new_pages - pages_per_req

    num1_g = num1[owner]
    num2_g = num2[owner]
    start_new_pages_g = start_new_pages[owner]
    end_new_pages_g = end_new_pages[owner]

    is_phase1 = local < num1_g
    is_phase2 = (~is_phase1) & (local < num1_g + num2_g)

    val_phase1 = last_loc_g + 1 + local

    rel2 = torch.clamp(local - num1_g, min=0)
    # torch.where below evaluates both branches per slot, so dead-lane page
    # indices must stay in range even where their phase is never selected.
    page_idx2 = torch.clamp(
        start_new_pages_g + rel2 // page_size, min=0, max=free_pages.numel() - 1
    )
    pos_in_page2 = rel2 % page_size
    val_phase2 = free_pages[page_idx2] * page_size + pos_in_page2

    rel3 = torch.clamp(local - num1_g - num2_g, min=0)
    page_idx3 = torch.clamp(end_new_pages_g - 1, min=0, max=free_pages.numel() - 1)
    val_phase3 = free_pages[page_idx3] * page_size + rel3

    out = torch.where(
        is_phase1, val_phase1, torch.where(is_phase2, val_phase2, val_phase3)
    )
    out_indices.copy_(out)


def alloc_decode_naive(
    seq_lens,
    last_loc,
    free_pages,
    out_indices,
    page_size,
    num_new_pages,
):
    if num_new_pages == 0:
        out_indices.copy_(last_loc + 1)
        return
    need_new_page = ((seq_lens - 1) % page_size == 0).to(torch.int64)
    new_page_rank = (torch.cumsum(need_new_page, 0) - need_new_page).clamp_(
        max=num_new_pages - 1
    )
    new_page_start = free_pages[new_page_rank] * page_size
    out_indices.copy_(torch.where(need_new_page.bool(), new_page_start, last_loc + 1))


class PagedTokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Same interface as `TokenToKVPoolAllocator`, but the indices handed to one
    request are always page-aligned.

    TODO: fuse last_loc into the kernel.
    """

    supports_reuse_guard = True

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        self.num_pages = size // page_size
        self.debug_mode = envs.SGLANG_DEBUG_MEMORY_POOL.get()
        self.use_triton_kernels = current_platform.capabilities.supports_triton
        self.supports_fused_decode_write = (
            type(self) is PagedTokenToKVPoolAllocator
            and self.use_triton_kernels
            and not self.debug_mode
        )

        # Pre-warm the torch.unique used by free(): on ROCm the first call
        # JIT-compiles rocPRIM sort/unique kernels and costs ~200ms.
        if _is_hip and torch.cuda.is_available():
            try:
                _warmup = torch.arange(1024, dtype=torch.int64, device=device)
                _ = torch.unique(_warmup // page_size)
                torch.cuda.synchronize()
            except Exception:
                pass
        self.clear()

    def available_size(self):
        return (len(self.free_pages) + self.num_staged_pages) * self.page_size

    def get_all_free_pages(self):
        return torch.cat((self.free_pages, *self.staged_pages))

    def set_reuse_guard_event(self, event: torch.cuda.Event | None) -> None:
        """Cover KV writes still in flight when the scheduler releases pages.

        PD transfers are not stream-ordered with those writes. Freed pages stay
        staged until allocation pressure requires a merge, which waits below.
        """
        self._reuse_guard_event = event

    def merge_and_sort_free(self):
        if not self.staged_pages:
            return
        if self._staged_guard_event is not None:
            self._staged_guard_event.synchronize()
            self._staged_guard_event = None
        self.free_pages, _ = torch.sort(self.get_all_free_pages())
        self.staged_pages = []
        self.num_staged_pages = 0

    def alloc(self, need_size: int):
        # page-aligned allocation, returning contiguous indices of pages
        if self.debug_mode:
            assert need_size % self.page_size == 0, (
                "The allocation size should be page-aligned"
            )

        num_pages = need_size // self.page_size
        if num_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_pages > len(self.free_pages):
            return None

        out_pages = self.free_pages[:num_pages]
        self.free_pages = self.free_pages[num_pages:]
        self.last_alloc_used_dirty = (
            self.need_sort
            or (self._consumed_pages + num_pages > self._clean_upto_pages)
        )
        self._consumed_pages += num_pages

        out_indices = (
            out_pages[:, None] * self.page_size
            + torch.arange(self.page_size, device=self.device)
        ).reshape(-1)

        return out_indices

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        bs = len(prefix_lens)
        # Strict upper bound on num_new_pages: one request's page count grows
        # by less than extend_len / page_size + 1, so the sum is below this.
        max_new_pages = extend_num_tokens // self.page_size + bs + 1
        if max_new_pages > len(self.free_pages):
            self.merge_and_sort_free()

        if max_new_pages > len(self.free_pages):
            # The bound cannot prove the pool is deep enough, and both kernels
            # read past free_pages when it is not: the Triton one out of
            # bounds, the native one clamping to duplicate rows. Pay for the
            # exact count before launching. The fast path leaves it until
            # after, which is what get_num_new_pages' CPU tensors are for.
            if num_new_pages is None:
                num_new_pages = get_num_new_pages(
                    seq_lens=seq_lens_cpu,
                    page_size=self.page_size,
                    prefix_lens=prefix_lens_cpu,
                )
            if num_new_pages > len(self.free_pages):
                return None

        out_indices = torch.empty(
            (extend_num_tokens,), dtype=torch.int64, device=self.device
        )

        if self.use_triton_kernels:
            alloc_extend_kernel[(bs,)](
                prefix_lens,
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                self.page_size,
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

        if num_new_pages is None:
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.page_size,
                prefix_lens=prefix_lens_cpu,
            )

        self.free_pages = self.free_pages[num_new_pages:]
        self._consumed_pages += num_new_pages
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: Optional[torch.Tensor],
        req_to_token_write: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        swa: Optional[Tuple[PagedTokenToKVPoolAllocator, torch.Tensor]] = None,
    ):
        """req_to_token_write=(req_to_token, req_pool_indices): read last_loc from
        and write the new slot to req_to_token in the same launch (last_loc unused).
        swa=(swa_allocator, full_to_swa): also allocate and map the SWA slot."""
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        bs = len(seq_lens)
        allocators = [self] if swa is None else [self, swa[0]]
        for a in allocators:
            if bs > len(a.free_pages):
                a.merge_and_sort_free()

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )
        if any(num_new_pages > len(a.free_pages) for a in allocators):
            return None

        out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
        if req_to_token_write is not None:
            req_to_token, req_pool_indices = req_to_token_write
            alloc_decode_kernel[(bs,)](
                seq_lens,
                None,
                self.free_pages,
                out_indices,
                self.page_size,
                swa_free_page_ptr=None if swa is None else swa[0].free_pages,
                full_to_swa_ptr=None if swa is None else swa[1],
                req_pool_indices_ptr=req_pool_indices,
                req_to_token_ptr=req_to_token,
                req_to_token_stride=req_to_token.stride(0),
                FUSED=True,
                HAS_SWA=swa is not None,
            )
        elif self.use_triton_kernels:
            alloc_decode_kernel[(bs,)](
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                self.page_size,
            )
        else:
            alloc_decode_naive(
                seq_lens,
                last_loc,
                self.free_pages,
                out_indices,
                self.page_size,
                num_new_pages,
            )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        for a in allocators:
            a.free_pages = a.free_pages[num_new_pages:]
            if hasattr(a, "_consumed_pages"):
                a._consumed_pages += num_new_pages
        return out_indices

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.free_group is None:
            self._release_page_ids(torch.unique(free_index // self.page_size))
        else:
            self.free_group.append(self._copy_for_free_group(free_index))

        if self.debug_mode:
            self._debug_check_no_duplicate_pages()

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        """Fixed-shape free(): page-aligned start plus contiguous per-page tokens
        make ``free_index[::page_size]`` hit each page once; no torch.unique sync."""
        if free_index.numel() == 0:
            return

        ps = self.page_size
        assert start_pos % ps == 0, f"segment start {start_pos} is not page-aligned"
        reps = free_index[::ps]

        if self.debug_mode:
            # reference unique on CPU: the NPU subclass deliberately avoids device unique
            assert torch.equal(
                torch.sort(reps.cpu() // ps)[0],
                torch.unique(free_index.cpu() // ps),
            )

        self.free_page_ids(reps // ps)

    def free_page_ids(self, page_ids: torch.Tensor):
        """Free exactly these pages; no page twice, no dedup."""
        if page_ids.numel() == 0:
            return

        if self.free_group is None:
            self._release_page_ids(page_ids)
            if self.debug_mode:
                self._debug_check_no_duplicate_pages()
        else:
            self.free_page_ids_group.append(self._copy_for_free_group(page_ids))

    def _debug_check_no_duplicate_pages(self):
        pages = self.get_all_free_pages()
        assert len(torch.unique(pages)) == len(pages)

    def _release_page_ids(self, *page_ids: torch.Tensor):
        if self.need_sort:
            self.staged_pages.extend(page_ids)
            self.num_staged_pages += sum(ids.numel() for ids in page_ids)
            if self._reuse_guard_event is not None:
                # Events come from successive forwards on the same stream, so
                # the latest also covers writes guarded by earlier events.
                self._staged_guard_event = self._reuse_guard_event
        else:
            if _M31_V17_FREE_PAGE_NO_FENCE:
                self.free_pages = torch.cat((self.free_pages, *page_ids))
                self._pushed_pages += sum(ids.numel() for ids in page_ids)
            else:
                self.free_pages = torch.cat((*page_ids, self.free_pages))

    def note_step_launched(self) -> None:
        if _M31_V17_FREE_PAGE_NO_FENCE and not self.need_sort:
            self._launched_watermarks.append(self._pushed_pages)

    def note_step_processed(self, *, forward_synced: bool) -> None:
        if not (_M31_V17_FREE_PAGE_NO_FENCE and not self.need_sort):
            return
        if not self._launched_watermarks:
            return
        watermark = self._launched_watermarks.popleft()
        if forward_synced and watermark > self._clean_upto_pages:
            self._clean_upto_pages = watermark

    def free_group_begin(self):
        super().free_group_begin()
        self.free_page_ids_group = []

    def free_group_end(self):
        super().free_group_end()
        if self.free_page_ids_group:
            self._release_page_ids(torch.cat(self.free_page_ids_group))
            self.free_page_ids_group = []
        if self.debug_mode:
            # the no-double-free contract can only break across a group's calls
            self._debug_check_no_duplicate_pages()

    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(
            1, self.num_pages + 1, dtype=torch.int64, device=self.device
        )
        self.free_group = None
        self.free_page_ids_group = []
        # need_sort only: freed pages wait here, unsorted, until an alloc runs short.
        self.staged_pages: list[torch.Tensor] = []
        self.num_staged_pages = 0
        self._reuse_guard_event = None
        self._staged_guard_event = None
        self._consumed_pages = 0
        self._pushed_pages = len(self.free_pages)
        self._clean_upto_pages = len(self.free_pages)
        self._launched_watermarks: deque[int] = deque()
        self.last_alloc_used_dirty = False

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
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
