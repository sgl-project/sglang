from __future__ import annotations

from sglang.srt.mem_cache.cache_init_params import CacheInitParams

"""
Copyright 2023-2024 SGLang Team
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

"""
The radix tree data structure for managing the KV cache.
"""

import heapq
import logging
import sys
import time
from array import array
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Iterator, List, Optional, Tuple, Union

import msgspec
import torch

logger = logging.getLogger(__name__)

from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.managers.mm_cache_proof import is_mm_page_proof_namespace
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.cpp_utils.native_hash import (
    get_native_hash,
    get_native_media_hash,
)
from sglang.srt.mem_cache.events import KVCacheEventRecorder, LoRANameTable
from sglang.srt.mem_cache.utils import (
    get_eviction_strategy,
    split_node_hash_value,
)
from sglang.srt.multimodal.cache.prefix_identity import (
    EMPTY_MEDIA_PREFIX,
    MediaPrefixIdentity,
)
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


class RadixKey:
    """is_bigram=True: token_ids holds raw tokens (N+1 for N bigrams); slices share one boundary token."""

    __slots__ = (
        "token_ids",
        "extra_key",
        "cache_salt",
        "request_cache_salt",
        "is_bigram",
        "limit",
        "media_identity",
    )

    def __init__(
        self,
        token_ids: array[int],
        extra_key: Optional[str] = None,
        is_bigram: bool = False,
        limit: Optional[int] = None,
        cache_salt: Optional[str] = None,
        request_cache_salt: str | None | msgspec.UnsetType = msgspec.UNSET,
        media_identity: Optional[MediaPrefixIdentity] = None,
    ):
        # token ids sequence (raw ints in both modes)
        self.token_ids = token_ids
        # Namespaces the tree and storage; KV events see only its LoRA name.
        self.extra_key = extra_key
        # Engine namespace for tree matching, storage and opaque block IDs.
        self.cache_salt = cache_salt or None
        # Supplied request namespace: event metadata, not a matching/storage key.
        self.request_cache_salt = (
            self.cache_salt
            if request_cache_salt is msgspec.UNSET
            else request_cache_salt or None
        )
        # bigram view over token_ids: length = max(0, len(token_ids) - 1)
        self.is_bigram = is_bigram
        # Optional cap on raw tokens: behave as if token_ids were sliced to
        # token_ids[:limit], without the O(n) copy. None = use all tokens.
        self.limit = limit
        self.media_identity = media_identity or EMPTY_MEDIA_PREFIX

    @classmethod
    def from_req(
        cls,
        req: Req,
        token_ids: array[int],
        *,
        is_bigram: bool = False,
        limit: Optional[int] = None,
    ) -> RadixKey:
        if is_mm_page_proof_namespace(req.cache_salt):
            token_ids = req.cache_key_token_ids(token_ids)
        # Avoid keyword dispatch on the request-key hot path.
        return cls(
            token_ids,
            req.extra_key,
            is_bigram,
            limit,
            req.cache_salt,
            req._user_cache_salt,
            req.media_prefix_identity,
        )

    @classmethod
    def prefix_hash_key_from_req(cls, req: Req, token_ids: array[int]) -> tuple:
        """Hashable prefix key for exact in-batch prefix deduplication.
        Keep in sync with ``from_req`` and ``child_key_at`` namespacing."""
        if is_mm_page_proof_namespace(req.cache_salt):
            token_ids = req.cache_key_token_ids(token_ids)
        return (
            tuple(token_ids),
            req.extra_key,
            req.cache_salt or None,
            req.media_prefix_identity.slice(0, len(token_ids)).boundaries,
        )

    def _raw_len(self) -> int:
        n = len(self.token_ids)
        if self.limit is not None and self.limit < n:
            return self.limit
        return n

    def raw_token_ids(self) -> array:
        """token_ids honoring `limit` (copies only when capped)."""
        n = self._raw_len()
        t = self.token_ids
        return t if n == len(t) else t[:n]

    def __len__(self) -> int:
        n = len(self.token_ids)
        if self.limit is not None and self.limit < n:
            n = self.limit
        return (n - 1 if n > 0 else 0) if self.is_bigram else n

    # TODO(Jialin): vectorize with numpy without PyLong boxing
    def __iter__(self) -> Iterator:
        t = self.token_ids
        n = self._raw_len()
        if self.is_bigram:
            for i in range(n - 1 if n > 0 else 0):
                yield (t[i], t[i + 1])
        elif n == len(t):
            yield from t
        else:
            for i in range(n):
                yield t[i]

    def __getitem__(self, idx: Union[int, slice]) -> RadixKey:
        # Normalize int -> 1-element slice so the rest handles one shape.
        if isinstance(idx, int):
            if idx < 0:
                idx += len(self)
            if idx < 0 or idx >= len(self):
                raise IndexError(f"RadixKey index out of range: {idx}")
            idx = slice(idx, idx + 1)
        start, stop, step = idx.indices(len(self))
        if step != 1:
            raise ValueError("RadixKey slice step must be 1")
        stop = max(start, stop)

        if self.is_bigram:
            # bigrams [start, stop) span raw tokens [start, stop + 1);
            # empty slice -> empty raw tokens (not a dangling boundary token).
            raw = self.token_ids[start : stop + 1] if stop > start else array("q")
            return RadixKey(
                raw,
                self.extra_key,
                is_bigram=True,
                cache_salt=self.cache_salt,
                media_identity=self.media_identity.slice(
                    start, stop + 1 if stop > start else start
                ),
                request_cache_salt=self.request_cache_salt,
            )
        return RadixKey(
            self.token_ids[start:stop],
            self.extra_key,
            cache_salt=self.cache_salt,
            media_identity=self.media_identity.slice(start, stop),
            request_cache_salt=self.request_cache_salt,
        )

    def __repr__(self) -> str:
        preview = self.token_ids[:10]
        return f"RadixKey(extra_key={self.extra_key!r}, cache_salt={self.cache_salt!r}, token_ids={preview}{'...' if len(self.token_ids) > 10 else ''}, is_bigram={self.is_bigram})"

    def page_aligned(self, page_size: int) -> RadixKey:
        if page_size == 1:
            return self
        key_len = len(self)
        aligned_len = (key_len // page_size) * page_size
        if aligned_len == key_len and self.limit is None:
            return self
        return self[:aligned_len]

    def page_aligned_view(self, page_size: int) -> RadixKey:
        """Page-aligned view via ``limit`` without copying ``token_ids``."""
        if page_size == 1:
            return self
        key_len = len(self)
        aligned_len = (key_len // page_size) * page_size
        if aligned_len == key_len:
            return self
        raw_limit = aligned_len + int(self.is_bigram and aligned_len > 0)
        return RadixKey(
            self.token_ids,
            self.extra_key,
            self.is_bigram,
            raw_limit,
            self.cache_salt,
            self.request_cache_salt,
            self.media_identity,
        )

    def maybe_to_bigram_view(
        self,
        is_eagle: bool,
        value: Optional[torch.Tensor] = None,
    ) -> Tuple[RadixKey, Optional[torch.Tensor]]:
        # O(1): flip the bigram flag instead of materializing a tuple list.
        # value is paired with raw tokens and gets truncated to the bigram count.
        if is_eagle and not self.is_bigram:
            self.is_bigram = True
            if value is not None:
                value = value[: len(self)]
        return self, value

    def _check_compatible(self, other: RadixKey) -> None:
        if self.extra_key != other.extra_key:
            raise ValueError(
                f"RadixKey operations require matching extra_key, but got "
                f"{self.extra_key=} != {other.extra_key=}"
            )
        if self.cache_salt != other.cache_salt:
            raise ValueError(
                f"RadixKey operations require matching cache_salt, but got "
                f"{self.cache_salt=} != {other.cache_salt=}"
            )

    def match(self, other: RadixKey, page_size: int = 1) -> int:
        """Logical-unit prefix length shared with ``other``. Result is rounded down to ``page_size``."""
        return self.match_at(other, offset=0, page_size=page_size)

    def match_at(self, other: RadixKey, offset: int, page_size: int = 1) -> int:
        """Match without slicing while preserving bigram boundaries and limit semantics."""
        if self.extra_key != other.extra_key or self.cache_salt != other.cache_salt:
            self._check_compatible(other)
        if self.is_bigram != other.is_bigram:
            raise ValueError("RadixKey operations require matching bigram modes")
        t0, t1 = self.token_ids, other.token_ids
        assert type(t0) is type(t1), (type(t0), type(t1))
        len_t0, len_t1 = len(t0), len(t1)
        raw0 = self.limit if self.limit is not None and self.limit < len_t0 else len_t0
        raw1 = (
            other.limit if other.limit is not None and other.limit < len_t1 else len_t1
        )
        len_self = (raw0 - 1 if raw0 > 0 else 0) if self.is_bigram else raw0
        len_other = (raw1 - 1 if raw1 > 0 else 0) if self.is_bigram else raw1
        if offset < 0 or offset > len_other:
            raise IndexError(f"RadixKey offset out of range: {offset}")
        n = raw0 if raw0 < raw1 - offset else raw1 - offset
        if self.media_identity.boundaries or other.media_identity.boundaries:
            n = self.media_identity.common_prefix(other.media_identity, offset, n)

        # Fast-path full-node matches (internal hops) and immediate mismatches.
        if n == 0 or t0[0] != t1[offset]:
            return 0
        if n == 1 or (
            t0[n - 1] == t1[offset + n - 1]
            and (t0 if n == len_t0 else t0[:n])
            == (t1 if offset == 0 and n == len_t1 else t1[offset : offset + n])
        ):
            matched = min(n - int(self.is_bigram), len_self, len_other - offset)
            return max(
                0, (matched // page_size) * page_size if page_size > 1 else matched
            )

        # Exponential search for the first diverging token: gallop in doubling
        # windows (one C-level slice compare each), then binary-search the window
        # holding the divergence -- no per-token Python loop on long shared prefixes.
        matched_tokens = n
        lo = 0
        step = 1
        while lo < n:
            hi = lo + step if lo + step < n else n
            if t0[lo:hi] != t1[offset + lo : offset + hi]:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if t0[lo:mid] == t1[offset + lo : offset + mid]:
                        lo = mid
                    else:
                        hi = mid
                matched_tokens = lo
                break
            lo = hi
            step *= 2

        if self.is_bigram:
            matched = max(0, min(matched_tokens - 1, len_self, len_other - offset))
            return (matched // page_size) * page_size if page_size > 1 else matched

        matched_tokens = min(matched_tokens, len_self, len_other - offset)
        if page_size == 1:
            return matched_tokens
        return (matched_tokens // page_size) * page_size

    def child_key(self, page_size: int = 1):
        """Hashable dict-key for the first ``page_size`` logical units, namespaced by ``extra_key``."""
        return self.child_key_at(offset=0, page_size=page_size)

    def child_key_at(self, offset: int, page_size: int = 1):
        """Hashable child key at ``offset`` without slicing token storage."""
        if offset < 0 or offset + page_size > len(self):
            raise IndexError(
                f"RadixKey child range out of bounds: offset={offset}, "
                f"page_size={page_size}, len={len(self)}"
            )
        t = self.token_ids
        if self.is_bigram:
            if page_size == 1:
                plain = (t[offset], t[offset + 1])
            else:
                plain = tuple(
                    (t[j], t[j + 1]) for j in range(offset, offset + page_size)
                )
        else:
            plain = (
                t[offset] if page_size == 1 else tuple(t[offset : offset + page_size])
            )
        if self.media_identity.boundaries:
            # retain full identity even when the page starts inside a media span
            identity = self.media_identity.slice(
                offset, offset + page_size + int(self.is_bigram)
            ).boundaries
            if identity:
                plain = (plain, identity)
        if self.cache_salt is not None:
            return ((self.extra_key, self.cache_salt), plain)
        return plain if self.extra_key is None else (self.extra_key, plain)


@get_native_hash.register(RadixKey)
def _hash_radix_key(key, prior_digest, page_size=None):
    if not key.media_identity.boundaries:
        return get_native_hash.dispatch(object)(key, prior_digest, page_size)
    return get_native_media_hash(
        key.raw_token_ids(),
        len(key),
        key.is_bigram,
        key.media_identity.slice(0, key._raw_len()).boundaries,
        prior_digest,
        page_size,
    )


class TreeNode:
    counter = 0

    def __init__(self, id: Optional[int] = None, priority: int = 0):
        self.children = defaultdict(TreeNode)
        self.parent: TreeNode = None
        self.key: RadixKey = None
        self.value: Optional[torch.Tensor] = None
        self.lock_ref = 0
        self.last_access_time = time.monotonic()
        self.creation_time = time.monotonic()

        self.hit_count = 0
        # store hash values of each pages
        self.hash_value: Optional[List[str]] = None
        # Namespace-aware hashes used only for external KV events.
        self.event_hash_value: Optional[List[str]] = None
        # priority for priority-aware eviction
        self.priority = priority

        self.id = TreeNode.counter if id is None else id
        TreeNode.counter += 1

    @property
    def evicted(self):
        return self.value is None

    def __lt__(self, other: TreeNode):
        return self.last_access_time < other.last_access_time


class RadixCache(BasePrefixCache):
    supports_media_prefix = True

    def __init__(self, params: CacheInitParams):
        self.disable = params.disable
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.page_size = params.page_size
        self.is_eagle = params.is_eagle
        self.eviction_policy = params.eviction_policy.lower()

        # A disabled tree holds nothing, so it reports no KV events and never
        # evicts; its eviction policy config is not built or validated.
        self.kv_events = KVCacheEventRecorder(
            enabled=params.enable_kv_cache_events and not self.disable,
            page_size=self.page_size,
            dynamo_format=params.dynamo_kv_event_format,
            lora_names=params.kv_event_lora_names,
        )

        if params.enable_metrics:
            self.init_metrics_collector()

        if self.token_to_kv_pool_allocator:
            self.logical_page_size = self.token_to_kv_pool_allocator.page_size
            dev = self.token_to_kv_pool_allocator.device
            if isinstance(dev, (str, torch.device)):
                self.device = torch.device(dev)
            else:
                self.device = torch.device("cpu")
        else:
            self.logical_page_size = self.page_size
            self.device = torch.device("cpu")
        if is_cp_sharded_padded():
            self.logical_page_size *= get_cp_strategy().cp_size

        self.eviction_strategy = get_eviction_strategy(
            "lru" if self.disable else self.eviction_policy,
            None if self.disable else params.eviction_policy_config,
        )

        self.evictable_leaves = set()
        self.reset()

    @classmethod
    def create_simulated(
        self,
        disable: bool = False,
        mock_allocator: Optional[Any] = None,
        page_size: int = 1,
        enable_kv_cache_events: bool = False,
        dynamo_kv_event_format: bool = False,
        kv_event_lora_names: Optional[LoRANameTable] = None,
    ) -> RadixCache:
        """Init a radix cache without memory pools for simulation purpose."""
        params = CacheInitParams(
            disable=disable,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=mock_allocator,
            page_size=page_size,
            enable_kv_cache_events=enable_kv_cache_events,
            dynamo_kv_event_format=dynamo_kv_event_format,
            kv_event_lora_names=kv_event_lora_names,
        )
        return RadixCache(params)

    ##### Public API #####

    def reset(self):
        # Initialize root with minimum priority so any real priority overrides it
        self.root_node = TreeNode(priority=-sys.maxsize)
        self.root_node.key = RadixKey(token_ids=array("q"), extra_key=None)
        self.root_node.value = []
        self.root_node.lock_ref = 1
        self.root_node.hash_value = []
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self.evictable_leaves.clear()
        self._empty_device_indices = torch.empty(
            (0,), dtype=torch.int64, device=self.device
        )
        self._empty_match_result = MatchResult(
            device_prefix_len=0,
            last_device_node=self.root_node,
            last_host_node=self.root_node,
            best_match_node=self.root_node,
        )
        self.kv_events.record_all_cleared()

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        """Find the longest cached prefix of ``key`` in the radix tree.

        The logical namespace for prefix matching is determined by both the
        token id sequence and the optional ``extra_key`` carried by ``RadixKey``.
        Entries that share identical leading token ids but have *different*
        ``extra_key`` values are intentionally kept disjoint and never share
        prefix nodes. This is useful to:

        * Isolate KV cache lines for different LoRA / adapter IDs.
        * Separate requests that intentionally should not share state (e.g.,
          different sampling salt, cache version, or retrieval augmentation
          context) by supplying a distinct ``extra_key``.

        Args:
            params (MatchPrefixParams): Parameters containing the lookup key
                with a list of token ids and an optional ``extra_key`` namespace tag.
                If ``page_size > 1`` the length is internally truncated to a multiple
                of ``page_size`` before matching. Passing an empty key returns an
                empty result with the root as the last node.

        Returns:
            MatchResult: ``device_prefix_len`` is the length of the longest
            cached prefix (may be 0).
            ``last_device_node`` and ``last_host_node`` (currently the same) are the tree node objects
            representing the terminal node of the matched prefix. This method
            may mutate internal structure by splitting an existing node if the
            match ends inside a stored segment.

        Internal updates:
            * Refreshes access metadata (timestamps) used by the
                configured eviction strategy.
            * If the lookup ends inside a stored segment the node is split once
                to expose a precise boundary; this structural refinement improves
                subsequent match efficiency and does not duplicate data.
        """
        key = params.key
        key, _ = key.maybe_to_bigram_view(self.is_eagle)

        if self.disable or len(key) == 0:
            return self._empty_match_result

        key = key.page_aligned_view(self.page_size)

        if len(key) == 0:
            return self._empty_match_result

        value, last_node = self._match_prefix_helper(self.root_node, key)
        return MatchResult(
            device_prefix_len=sum(len(v) for v in value),
            last_device_node=last_node,
            last_host_node=last_node,
            best_match_node=last_node,
        )

    def touch_prefix(self, key: RadixKey) -> None:
        key, _ = key.maybe_to_bigram_view(self.is_eagle)
        if self.disable or len(key) == 0:
            return
        key = key.page_aligned_view(self.page_size)
        if len(key) == 0:
            return
        self._match_prefix_helper(self.root_node, key)

    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)

        key = params.key
        value = params.value
        priority = params.priority
        inserted_len = params.inserted_len

        key, value = key.maybe_to_bigram_view(self.is_eagle, value)
        key = key.page_aligned_view(self.page_size)
        if value is not None:
            value = value[: len(key)]
        else:
            # Debug/test fallback: use token ids themselves as values.
            value = torch.tensor(key.token_ids[: len(key)], dtype=torch.int64)

        prefix_len, last_node = self._insert_helper(
            self.root_node, key, value, priority, inserted_len
        )
        return InsertResult(prefix_len=prefix_len, last_device_node=last_node)

    def _insert_cache(
        self,
        req: Req,
        token_ids,
        *,
        key_limit: Optional[int] = None,
        split_prompt: bool = False,
    ) -> Tuple[RadixKey, torch.Tensor, int]:
        """Insert the page-aligned key of ``token_ids`` (cut at ``key_limit``)
        and free the duplicates it exposed; returns (key, row slice, matched)."""
        kv_indices = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, : len(token_ids)
        ]
        radix_key = RadixKey.from_req(
            req,
            token_ids,
            is_bigram=self.is_eagle,
        ).page_aligned(self.page_size)
        if key_limit is not None:
            radix_key = radix_key[:key_limit]
        key_len = len(radix_key)
        values = kv_indices[:key_len].to(dtype=torch.int64, copy=True)

        # Radix Cache takes one ref in memory pool
        priority = req.priority or 0
        result = self.insert(
            InsertParams(
                key=radix_key,
                value=values,
                inserted_len=req.kv.cache_inserted_len,
                priority=priority,
            )
        )
        req.kv.record_insert(key_len, result.prefix_len)
        if split_prompt:
            # Split the leaf at the prompt boundary so eviction can drop the
            # output KV without the prompt; a prefix re-insert only changes topology.
            prompt_key = RadixKey.from_req(
                req,
                token_ids[: len(req.origin_input_ids)],
                is_bigram=self.is_eagle,
            ).page_aligned(self.page_size)
            if 0 < len(prompt_key) < key_len:
                self.insert(
                    InsertParams(
                        key=prompt_key,
                        value=values[: len(prompt_key)],
                        inserted_len=len(prompt_key),
                        priority=min(priority + 1, torch.iinfo(torch.int64).max),
                    )
                )

        self.token_to_kv_pool_allocator.free_segment(
            kv_indices[req.kv.cache_protected_len : result.prefix_len],
            start_pos=req.kv.cache_protected_len,
        )
        return radix_key, kv_indices, result.prefix_len

    def checkpoint(self, req: Req, *, up_to: int):
        if self.disable:
            return
        if req.bidir_prefix_len >= 0:
            up_to = min(up_to, req.bidir_prefix_len)
            if up_to <= 0:
                return
        token_ids = req.full_untruncated_fill_ids[:up_to]
        # Pure-SWA trees never cache what the window already evicted.
        window_evict_floor = req.kv.window_evict_floor
        key_limit = (
            ceil_align(window_evict_floor, self.page_size)
            if window_evict_floor > 0
            else None
        )
        radix_key, _, _ = self._insert_cache(
            req, token_ids, key_limit=key_limit, split_prompt=True
        )

        # The prefix indices could be updated, reuse it
        match_result = self.match_prefix(MatchPrefixParams(key=radix_key))
        new_last_node = match_result.last_device_node
        new_indices = self.path_device_indices(new_last_node)
        assert len(new_indices) == len(radix_key), (
            f"{len(new_indices)=}, {len(radix_key)=}"
        )

        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
            new_indices[req.kv.cache_protected_len :],
        )

        # With page_size > 1 the partial page stays in the request's row but not
        # in the tree; cache_protected_len marks the tree-owned part so the next
        # checkpoint or release_kv_cache frees the rest.
        req.kv.protect_prefix(len(new_indices))

        self.unlock(req.lock)
        req.lock = self.lock(new_last_node)
        req.last_node = new_last_node

    def pretty_print(self):
        self._print_helper(self.root_node, 0)
        print(f"#tokens: {self.total_size()}")

    def total_size(self):
        return self._total_size_helper()

    def evict(self, params: EvictParams) -> EvictResult:
        if self.disable:
            return EvictResult()

        start_time = time.perf_counter()
        num_tokens = params.num_tokens
        leaves = list(self.evictable_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)

            # Tree values are page-aligned copies of a kv row: page-exact segment.
            self.token_to_kv_pool_allocator.free_segment(x.value, start_pos=0)
            num_evicted += len(x.value)
            self._delete_leaf(x)

            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            self.kv_events.record_remove(x)

        self.update_eviction_metrics(num_evicted, start_time)
        return EvictResult(num_tokens_evicted=num_evicted)

    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 0:
                self.evictable_size_ -= len(node.key)
                self.protected_size_ += len(node.key)
                delta -= len(node.key)
            node.lock_ref += 1
            self._update_leaf_status(node)
            node = node.parent
        return IncLockRefResult(delta=delta)

    def dec_lock_ref(
        self, node: TreeNode, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 1:
                self.evictable_size_ += len(node.key)
                self.protected_size_ -= len(node.key)
                delta += len(node.key)
            node.lock_ref -= 1
            self._update_leaf_status(node)
            if node.parent is None:
                assert node is self.root_node, (
                    "This request holds the node from another tree"
                )
            node = node.parent
        return DecLockRefResult(delta=delta)

    def supports_prefix_sharing(self) -> bool:
        return not self.disable

    def evictable_size(self):
        return self.evictable_size_

    def protected_size(self):
        # protected size refers to the size of the cache that is locked
        return self.protected_size_

    def all_values_flatten(self):
        values = []

        def _dfs_helper(node: TreeNode):
            for _, child in node.children.items():
                values.append(child.value)
                _dfs_helper(child)

        _dfs_helper(self.root_node)
        return torch.cat(values)

    ##### Internal Helper Functions #####

    def path_device_indices(self, node: TreeNode) -> torch.Tensor:
        values = []
        while node is not self.root_node:
            values.append(node.value)
            node = node.parent
        if not values:
            return self._empty_device_indices
        values.reverse()
        return torch.cat(values)

    def _match_prefix_helper(self, node: TreeNode, key: RadixKey):
        access_time = time.monotonic()
        node.last_access_time = access_time

        key_len, key_offset = len(key), 0
        child_key = key.child_key_at(0, self.page_size)

        value = []
        while key_offset < key_len and child_key in node.children:
            child = node.children[child_key]
            child.last_access_time = access_time
            prefix_len = child.key.match_at(key, key_offset, page_size=self.page_size)
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                value.append(new_node.value)
                node = new_node
                break
            else:
                value.append(child.value)
                node = child
                key_offset += prefix_len

                if key_offset < key_len:
                    child_key = key.child_key_at(key_offset, self.page_size)

        return value, node

    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int):
        # new_node -> child
        # New node inherits child's priority (represents shared prefix)
        new_node = TreeNode(priority=child.priority)
        new_node.hit_count = child.hit_count
        new_node.children = {key.child_key_at(split_len, self.page_size): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len].clone()
        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:].clone()
        new_node.parent.children[key.child_key(self.page_size)] = new_node

        # Split hash_value if it was already computed, otherwise leave as None
        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.page_size
        )
        new_node.event_hash_value, child.event_hash_value = split_node_hash_value(
            child.event_hash_value, split_len, self.page_size
        )

        return new_node

    def _inc_hit_count(self, node: TreeNode):
        node.hit_count += 1

    def _insert_helper(
        self,
        node: TreeNode,
        key: RadixKey,
        value,
        priority: int = 0,
        inserted_len: int = 0,
    ):
        # Convert None priority to 0
        if priority is None:
            priority = 0
        access_time = time.monotonic()
        node.last_access_time = access_time
        # Update priority along the path (take max to propagate higher priority)
        node.priority = max(node.priority, priority)
        key_len = len(key)
        if key_len == 0:
            return 0, node

        child_key = key.child_key_at(0, self.page_size)

        total_prefix_length = 0
        while total_prefix_length < key_len and child_key in node.children:
            node = node.children[child_key]
            node.last_access_time = access_time
            prefix_len = node.key.match_at(
                key, total_prefix_length, page_size=self.page_size
            )
            total_prefix_length += prefix_len

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                new_node.priority = max(new_node.priority, priority)
                node = new_node
            else:
                node.priority = max(node.priority, priority)
            # Nodes this request already inserted were counted back then.
            if total_prefix_length > inserted_len:
                self._inc_hit_count(node)
            if total_prefix_length < key_len:
                child_key = key.child_key_at(total_prefix_length, self.page_size)

        if total_prefix_length < key_len:
            tail_key = (
                key
                if total_prefix_length == 0 and key.limit is None
                else key[total_prefix_length:]
            )
            tail_value = (
                value if total_prefix_length == 0 else value[total_prefix_length:]
            )
            new_node = TreeNode(priority=priority)
            new_node.parent = node
            new_node.key = tail_key
            new_node.value = tail_value.clone()
            if key_len > inserted_len:
                self._inc_hit_count(new_node)
            node.children[child_key] = new_node
            self.evictable_size_ += len(tail_key)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            # Hash will be computed lazily during event emission
            self.kv_events.record_store(new_node)
            node = new_node
        return total_prefix_length, node

    def _print_helper(self, node: TreeNode, indent: int):
        """Prints the radix tree in a human-readable format."""
        stack = [(node, indent)]
        while stack:
            current_node, current_indent = stack.pop()
            print(
                " " * current_indent,
                len(current_node.key),
                current_node.key.token_ids[:10],
                f"r={current_node.lock_ref}",
            )
            for key, child in current_node.children.items():
                stack.append((child, current_indent + 2))

                assert key == child.key.child_key(self.page_size), (
                    f"{key=}, {child.key.child_key(self.page_size)=}"
                )

    def _delete_leaf(self, node):
        key = node.key.child_key(self.page_size)
        v = node.parent.children.pop(key, None)
        assert v == node, f"parent does not have child key, {key}"

        self.evictable_size_ -= len(node.key)
        if node in self.evictable_leaves:
            self.evictable_leaves.remove(node)
        self._update_leaf_status(node.parent)

    def _update_leaf_status(self, node: TreeNode):
        if node.evicted or node.lock_ref > 0:
            if node in self.evictable_leaves:
                self.evictable_leaves.remove(node)
            return

        for child in node.children.values():
            if not child.evicted:
                if node in self.evictable_leaves:
                    self.evictable_leaves.remove(node)
                return

        if node not in self.evictable_leaves:
            self.evictable_leaves.add(node)

    def _total_size_helper(self):
        total_size = 0
        stack = [self.root_node]
        while stack:
            current_node = stack.pop()
            total_size += len(current_node.value)
            for child in current_node.children.values():
                if child.evicted:
                    continue
                stack.append(child)
        return total_size


if __name__ == "__main__":
    tree = RadixCache.create_simulated()

    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 3]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 3]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 4, 5]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 4, 5, 6, 7]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [8, 9, 10, 11, 12]))))
    tree.pretty_print()

    print(
        tree.match_prefix(
            MatchPrefixParams(key=RadixKey(token_ids=array("q", [1, 2, 3, 13, 14])))
        )
    )
