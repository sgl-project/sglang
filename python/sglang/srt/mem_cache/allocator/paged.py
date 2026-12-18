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

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.memory.allocator import (
    alloc_decode_kernel,
    alloc_extend_kernel,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.host_indices import (
    HostIndexState,
    check_host_index_state,
    mutation_guard,
)
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_hip

_is_hip = is_hip()
_HOST = torch.device("cpu")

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
    # use_host_indices(): the free pages live on the host and pages are chosen
    # there; every index tensor taken or handed out is a host tensor.
    host_indices = False
    _host_index_state = None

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

    @property
    def index_device(self) -> torch.device:
        """The device of the index tensors this allocator takes and hands out."""
        return _HOST if self.host_indices else torch.device(self.device)

    def supports_host_index_bookkeeping(self) -> bool:
        return type(self) is PagedTokenToKVPoolAllocator

    def validate_host_indices(self) -> None:
        if not self.supports_host_index_bookkeeping():
            raise ValueError(
                "this allocator implementation does not support host indices"
            )
        if self.host_indices:
            check_host_index_state(self)
            return
        if self.page_size <= 1:
            raise ValueError("host indices require a page size greater than one")
        if (
            self.available_size() != self.num_pages * self.page_size
            or self.staged_pages
            or self.free_group is not None
            or self.free_page_ids_group
            or self._reuse_guard_event is not None
            or self._staged_guard_event is not None
        ):
            raise RuntimeError("use_host_indices requires a fresh paged allocator")

    def _host_index_activation_fields(self) -> tuple[str, ...]:
        return (
            "host_indices",
            "_host_index_state",
            "supports_fused_decode_write",
            "free_pages",
            "free_group",
            "free_page_ids_group",
            "staged_pages",
            "num_staged_pages",
            "_reuse_guard_event",
            "_staged_guard_event",
        )

    def _use_host_indices(self, state: Optional[HostIndexState] = None) -> None:
        """Enable before first allocation; activate through ``use_host_indices``."""
        self.validate_host_indices()
        if self.host_indices:
            return
        if state is None:
            state = HostIndexState()
            state._owners = (self,)
        self.host_indices = True
        self._host_index_state = state
        self.supports_fused_decode_write = False
        self.clear()

    def _drop_host_index_views(self) -> None:
        pass

    def _host_release_ids(self, ids: torch.Tensor, floor: int) -> torch.Tensor:
        check_host_index_state(self)
        ids = ids.cpu()
        if bool((ids < floor).any()):
            raise ValueError("cannot release padding or negative token slots")
        return ids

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
        if self.host_indices:
            check_host_index_state(self)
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

        out_indices = (
            out_pages[:, None] * self.page_size
            + torch.arange(self.page_size, device=out_pages.device)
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
        device = self.device
        if self.host_indices:
            check_host_index_state(self)
            prefix_lens, seq_lens = prefix_lens_cpu, seq_lens_cpu
            last_loc = last_loc.cpu()
            device = _HOST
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
            (extend_num_tokens,), dtype=torch.int64, device=device
        )

        if self.use_triton_kernels and not self.host_indices:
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
                device,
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
        device = self.device
        if self.host_indices:
            check_host_index_state(self)
            device = _HOST
            seq_lens = seq_lens_cpu
            if last_loc is None or req_to_token_write is not None or swa is not None:
                raise ValueError(
                    "host indices require an explicit last_loc and no fused write"
                )
            last_loc = last_loc.cpu()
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

        out_indices = torch.empty((bs,), dtype=torch.int64, device=device)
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
        elif self.use_triton_kernels and not self.host_indices:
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
        return out_indices

    def free(self, free_index: torch.Tensor):
        if self.host_indices:
            free_index = self._host_release_ids(free_index, self.page_size)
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
        if self.host_indices:
            reps = self._host_release_ids(reps, ps)

        if self.debug_mode:
            # reference unique on CPU: the NPU subclass deliberately avoids device unique
            assert torch.equal(
                torch.sort(reps.cpu() // ps)[0],
                torch.unique(free_index.cpu() // ps),
            )

        self.free_page_ids(reps // ps)

    def free_page_ids(self, page_ids: torch.Tensor):
        """Free exactly these pages; no page twice, no dedup."""
        if self.host_indices:
            page_ids = self._host_release_ids(page_ids, 1)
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
            self.free_pages = torch.cat((*page_ids, self.free_pages))

    def free_group_begin(self):
        super().free_group_begin()
        self.free_page_ids_group = []

    def free_group_end(self):
        if self.host_indices:
            check_host_index_state(self)
            with self._host_index_state.mutation():
                self._free_group_end()
            return
        self._free_group_end()

    def _free_group_end(self):
        super().free_group_end()
        if self.free_page_ids_group:
            self._release_page_ids(torch.cat(self.free_page_ids_group))
            self.free_page_ids_group = []
        if self.debug_mode:
            # the no-double-free contract can only break across a group's calls
            self._debug_check_no_duplicate_pages()

    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        if self.host_indices:
            check_host_index_state(self)
        free_pages = torch.arange(
            1,
            self.num_pages + 1,
            dtype=torch.int64,
            device=_HOST if self.host_indices else self.device,
        )
        with mutation_guard(self._host_index_state):
            self.free_pages = free_pages
            self.free_group = None
            self.free_page_ids_group = []
            # need_sort only: freed pages wait here, unsorted, until an alloc
            # runs short.
            self.staged_pages: list[torch.Tensor] = []
            self.num_staged_pages = 0
            self._reuse_guard_event = None
            self._staged_guard_event = None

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
