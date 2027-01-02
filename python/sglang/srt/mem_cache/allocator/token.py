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

from typing import TYPE_CHECKING

import torch

from sglang.srt.mem_cache.allocator.base import (
    BaseTokenToKVPoolAllocator,
    _compact_staged_pages,
    _concat_free_and_staged,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache


class TokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """An allocator managing the indices to kv cache data."""

    def __init__(
        self,
        size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        super().__init__(size, 1, dtype, device, kvcache, need_sort)
        self.clear()

    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )
        self.free_group = None
        self.staged_pages: list[torch.Tensor] = []
        self.num_staged_pages = 0
        self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

    def available_size(self):
        # To avoid minor "len(free_pages) * 1" overhead
        return len(self.free_pages) + self.num_staged_pages

    def get_all_free_pages(self):
        return _concat_free_and_staged(self.free_pages, self.staged_pages)

    def merge_and_sort_free(self):
        if not self.staged_pages:
            return
        merged = self.get_all_free_pages()
        if self.need_sort:
            self.free_pages, _ = torch.sort(merged)
        else:
            self.free_pages = merged
        self.staged_pages = []
        self.num_staged_pages = 0

    def _stage_pages(self, *page_ids: torch.Tensor):
        for ids in page_ids:
            n = ids.numel()
            if n == 0:
                continue
            self.staged_pages.append(
                ids if ids.dtype == torch.int64 else ids.to(torch.int64)
            )
            self.num_staged_pages += n
        _compact_staged_pages(self.staged_pages)

    def alloc(self, need_size: int):
        if need_size > len(self.free_pages):
            self.merge_and_sort_free()

        if need_size > len(self.free_pages):
            return None

        select_index = self.free_pages[:need_size]
        self.free_pages = self.free_pages[need_size:]
        return select_index

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        # Copy to detach from mutable caller views (e.g., req_to_token rows) before deferral.
        owned = free_index.to(dtype=torch.int64, copy=True)
        if self.free_group is None:
            self._stage_pages(owned)
        else:
            self.free_group.append(owned)

    def free_group_end(self):
        pending, self.free_group = self.free_group, None
        if pending:
            self._stage_pages(*pending)

    def free_page_ids(self, page_ids: torch.Tensor):
        # page_size == 1: page ids are owned token ids.
        if page_ids.numel() == 0:
            return
        if self.free_group is None:
            self._stage_pages(page_ids)
        else:
            self.free_group.append(self._copy_for_free_group(page_ids))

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
