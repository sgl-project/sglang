"""
Copyright 2026 SGLang Team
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

from typing import TYPE_CHECKING, Sequence

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool, ReqToTokenPool


class NoKVPrefillCapacity(BaseTokenToKVPoolAllocator):
    """The scheduler's token budget for raw-K/V prefill, with no slot IDs.

    The common allocator interface supplies the admission limits and pool stats.
    Each reservation covers one full prompt and owns its request row until the
    forward retires. Page rounding preserves the admission limit of the KV pool
    this replaces.
    """

    def __init__(
        self,
        *,
        size: int,
        page_size: int,
        kvcache: NoOpMHATokenToKVPool,
        requests: ReqToTokenPool,
    ):
        super().__init__(size, page_size, kvcache.dtype, kvcache.device, kvcache, False)
        self.requests = requests
        self._reservations: dict[Req, int] = {}
        self._reserved_tokens = 0

    def available_size(self) -> int:
        return self.size // self.page_size * self.page_size - self._reserved_tokens

    def reserved_tokens(self) -> int:
        return sum(self._reservations.values())

    def reserve(self, *, reqs: list[Req], lengths: Sequence[int]) -> list[int]:
        if len(reqs) != len(lengths) or len(set(reqs)) != len(reqs):
            raise ValueError("No-KV prefill needs one token count per distinct request")
        if any(length < 0 for length in lengths):
            raise ValueError("No-KV prefill needs non-negative token counts")
        if any(
            req.inflight_steps
            or req.kv.req_pool_idx is not None
            or req in self._reservations
            for req in reqs
        ):
            raise RuntimeError("No-KV prefill requires fresh request rows")

        page = self.page_size
        charges = [-(-length // page) * page for length in lengths]
        total = sum(charges)
        available = self.available_size()
        if total > available:
            raise RuntimeError(
                f"No-KV prefill needs {total} tokens with {available} available"
            )

        rows = self.requests.alloc(reqs)
        if rows is None:
            raise RuntimeError("No-KV prefill ran out of request rows")
        self._reservations.update(zip(reqs, charges))
        self._reserved_tokens += total
        return rows

    def release_request(self, req: Req) -> bool:
        if req not in self._reservations or req.inflight_steps:
            return False
        self.requests.free(req)
        self._reserved_tokens -= self._reservations.pop(req)
        return True

    def clear(self) -> None:
        if self._reservations:
            raise RuntimeError("Cannot clear capacity while no-KV requests hold it")

    def alloc(self, need_size: int):
        raise RuntimeError("No-KV prefill does not allocate KV slots")

    def free(self, free_index):
        raise RuntimeError("No-KV prefill does not own KV slots")
