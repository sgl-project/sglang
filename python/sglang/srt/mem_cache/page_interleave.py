# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Logical-page KV sharding: placement arithmetic and shard-group resolution.

A *logical page* is ``shard_size`` consecutive, ``shard_size``-aligned physical
pages — one per rank of the shard group. Everything above the memory pool
(radix tree, allocator free list, ``req_to_token``, scheduler budgets) sees
only logical token slots, identical on every rank (SPMD); everything below
sees only its own physical pages; the boundary is the pure bijection below.

The shard group is the group across which KV storage is replicated today and
therefore can be striped without extra compute-time communication:

- GQA/MHA models: the **attention CP group** — the prefill CP strategy
  materializes the full chunk's K/V on every CP rank before the pool write.
- MLA models: the **attention TP group** — the latent KV projection is
  ``ReplicatedLinear``, so every attn-TP rank computes identical latent KV.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache import page_interleave_pool
from sglang.srt.mem_cache.allocator.page_interleave import (
    PageInterleavePoolAllocator,
)
from sglang.srt.runtime_context import get_parallel, get_schedule, get_spec
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin

logger = logging.getLogger(__name__)

# Keep enough assembled prefix KV for eight long-context requests. The
# new-token compute budget is independent: eight 1K extensions can fill an
# 8K prefill chunk even when each request has a nearly full-context prefix.
_KV_SHARD_SCRATCH_PREFIX_CONTEXTS = 8


class PageShardSpec(msgspec.Struct, frozen=True):
    """Everything both sides of any transfer need to reproduce the layout."""

    shard_rank: int
    shard_size: int
    page_size: int  # physical page size (kernel-visible)
    max_prefix_tokens: int  # scratch prefix-region capacity, granule-aligned
    chunk_tokens: int  # scratch chunk-region capacity, physical-page-aligned

    @property
    def scratch_rows(self) -> int:
        """Rows in each slot: assembled prefix, current batch chunk, trash page."""
        return self.max_prefix_tokens + self.chunk_tokens + self.page_size

    @property
    def logical_page_size(self) -> int:
        """The N*page_size span used to align prefix-gather scratch.

        Allocation, prefix matching, and chunk boundaries use the physical
        ``page_size``.
        """
        return self.shard_size * self.page_size


class PageInterleavePlacement:
    """``loc = Q*(N*ps) + r*ps + o`` -> owner ``r``, local physical row ``Q*ps + o``.

    Pure, stateless and invertible, so nothing has to be stored or kept
    coherent to translate. Because the allocator is
    mirrored, logical group ``Q`` resolves to local rows ``[Q*ps, (Q+1)*ps)``
    on every rank, so a reader computes a peer's source offset from arithmetic
    alone. Owned tokens form ``page_size``-long contiguous runs in both the
    logical and the local space.
    """

    def __init__(self, spec: PageShardSpec):
        self.spec = spec

    def owner_of(self, loc: torch.Tensor) -> torch.Tensor:
        ps, n = self.spec.page_size, self.spec.shard_size
        return (loc % (n * ps)) // ps

    def local_index(self, loc: torch.Tensor) -> torch.Tensor:
        ps, n = self.spec.page_size, self.spec.shard_size
        return (loc // (n * ps)) * ps + loc % ps

    def local_mask(self, loc: torch.Tensor, rank: int) -> torch.Tensor:
        return self.owner_of(loc) == rank

    def filter_local(self, loc: torch.Tensor, rank: int) -> torch.Tensor:
        """Logical slots -> this rank's physical pool rows, order-preserving."""
        return self.local_index(loc[self.local_mask(loc, rank)])


def prefix_gather_block_pages(
    *, tree_cache: BasePrefixCache, reqs: Sequence[Req], prefix_lens: Sequence[int]
) -> Optional[int]:
    """Size a regular allgather from mirrored host metadata without a GPU readback."""
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    if not isinstance(tree_cache, UnifiedRadixCache) or tree_cache.kv_shard_size == 1:
        return None
    prefixes = [
        (req, length) for req, length in zip(reqs, prefix_lens, strict=True) if length
    ]
    if len(prefixes) < 2:
        return None

    ps, n = tree_cache.page_size, tree_cache.kv_shard_size
    nodes = list(
        dict.fromkeys(req.last_node for req, _ in prefixes if req.last_node is not None)
    )
    paths = dict(zip(nodes, tree_cache.tree_core.collect_path_info(nodes)))
    covered = {}
    turns = 0
    extras = [0] * n
    for req, length in prefixes:
        # Only the tree-owned prefix can alias another row. A private
        # continuation still consumes pages even for identical input tokens.
        protected = min(length, req.kv.cache_protected_len)
        shared = 0
        for node in reversed(paths.get(req.last_node, ())):
            if node.path_start >= protected:
                continue
            end = min(node.path_end, protected)
            previous = covered.get(node.node_id, 0)
            covered[node.node_id] = max(previous, end)
            if previous:
                shared = min(previous, end)
                break

        # The unseen suffix is one cyclic run starting at its original offset.
        full, tail = divmod((length - shared) // ps, n)
        turns += full
        start = req.kv_rotation_base + shared // ps
        for i in range(tail):
            extras[(start + i) % n] += 1
    return turns + max(extras)


def get_kv_shard_group(use_mla_backend: bool) -> GroupCoordinator:
    """The group KV pages are striped across — the axis that replicates KV
    at rest, chosen by topology:

    - An active attention-CP group takes precedence: prefill CP replicates
      KV storage across CP ranks for every attention type (GQA via the
      full-chunk allgather, MLA via the CP latent-KV rebuild).
    - Without CP, MLA latent KV is still replicated across attention-TP
      (ReplicatedLinear projection), so the attn-TP group is the shard axis.
    - GQA without CP has no replicated axis (KV is head-sharded across TP);
      the returned trivial CP group has world_size 1, which disables
      sharding in get_kv_shard_group_info.
    """
    cp_group = get_parallel().attn_cp_group
    if cp_group.world_size > 1:
        return cp_group
    if use_mla_backend:
        return get_parallel().attn_tp_group
    return cp_group


def get_shared_kv_shard_pool(
    kvc: KVCacheConfigurator,
) -> Optional[PageInterleaveKVPoolMixin]:
    """Find a draft's sharded target through their shared logical allocator."""
    if not kvc.is_draft_worker:
        return None

    allocator = kvc.token_to_kv_pool_allocator
    if not isinstance(allocator, PageInterleavePoolAllocator):
        return None

    pool = allocator.get_kvcache()
    if not isinstance(pool, page_interleave_pool.PageInterleaveKVPoolMixin):
        raise ValueError("A sharded MTP draft requires the target's sharded KV pool.")
    if (
        allocator.shard_spec != pool.shard_spec
        or allocator.shard_size != pool.shard_spec.shard_size
        or allocator.page_size != pool.page_size
        or allocator.size != pool.size * allocator.shard_size
    ):
        raise ValueError(
            "The shared allocator and target KV pool have different shard layouts."
        )
    return pool


def get_kv_shard_group_info(
    kvc: KVCacheConfigurator,
) -> Tuple[Optional[int], int]:
    """``(shard_rank, shard_size)`` for the KV pool; ``(None, 1)`` disables."""
    if kvc.is_draft_worker:
        pool = get_shared_kv_shard_pool(kvc)
        if pool is None:
            return None, 1
        return pool.shard_spec.shard_rank, pool.shard_spec.shard_size
    if not get_parallel().enable_kv_cache_sharding:
        return None, 1
    group = get_kv_shard_group(kvc.use_mla_backend)
    if group.world_size <= 1:
        return None, 1
    return group.rank_in_group, group.world_size


def page_shard_row_bytes(kvc: KVCacheConfigurator) -> int:
    model_config = kvc.model_config
    kv_size = torch._utils._element_size(kvc.kv_cache_dtype)
    if kvc.use_mla_backend:
        from sglang.srt.configs.model_config import (
            get_dsa_index_head_dim,
            is_deepseek_dsa,
        )

        if is_deepseek_dsa(model_config.hf_config):
            from sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers import (
                calculate_mla_kv_cache_dim,
            )

            kv_dim = calculate_mla_kv_cache_dim(
                model_config=model_config, kv_cache_dtype=kvc.kv_cache_dtype
            )
            index_head_dim = get_dsa_index_head_dim(model_config.hf_config)
            # FP8 index K plus one FP32 scale per 128 elements. The scratch
            # indexer exists even when some persistent layers skip top-k.
            return kv_dim * kv_size + index_head_dim + index_head_dim // 128 * 4
        return (model_config.kv_lora_rank + model_config.qk_rope_head_dim) * kv_size
    return (
        model_config.get_num_kv_heads(get_parallel().attn_tp_size)
        * (model_config.head_dim + model_config.v_head_dim)
        * kv_size
    )


def make_page_shard_spec(kvc: KVCacheConfigurator) -> Optional[PageShardSpec]:
    """Provision eight full-context prefixes plus the batch's new-token budget.

    Prefix capacity must not shrink with the number of new tokens: eight
    long cached prefixes can accompany just 1K new tokens each. Round each
    context to a shard-group gather span before multiplying, so per-request
    padding cannot overflow the region even for an unaligned context length.

    This is a fixed eight-context prefix budget, independent of request limits
    or chunk size. Both scratch slots are charged against HBM before sizing
    persistent KV; large model contexts therefore reduce persistent capacity.
    Admission still checks the actual batch's padded prefix and chunk spans.

    MTP drafts inherit the target's exact bounds: both pools serve the same
    scheduled batch and logical locations, even if their model configs differ
    in context length.
    """
    if kvc.is_draft_worker:
        pool = get_shared_kv_shard_pool(kvc)
        return pool.shard_spec if pool is not None else None
    shard_rank, shard_size = get_kv_shard_group_info(kvc)
    if shard_rank is None:
        return None

    page_size = kvc.page_size
    granule = shard_size * page_size
    return PageShardSpec(
        shard_rank=shard_rank,
        shard_size=shard_size,
        page_size=page_size,
        max_prefix_tokens=_KV_SHARD_SCRATCH_PREFIX_CONTEXTS
        * ceil_align(kvc.model_config.context_len, granule),
        # chunked_prefill_size is the TOTAL new-token budget for the batch.
        chunk_tokens=ceil_align(get_schedule().chunked_prefill_size, page_size),
    )


def compute_page_shard_scratch_bytes(
    kvc: KVCacheConfigurator, *, include_mtp: bool = False
) -> int:
    """Fixed HBM cost of the double-buffered assembly scratch, charged against
    the KV budget before pool sizing. Use the same spec as the pool builders:
    two slots, each holding ONE layer's ``[prefix | chunk | trash page]``.

    ``include_mtp`` additionally budgets a target's single EAGLE MTP runner
    at the same KV geometry, as required by the draft pool builder. Its two
    scratch slots are reused across draft layers. Target sizing integration
    can opt into this estimate without changing the per-pool default.
    """
    spec = make_page_shard_spec(kvc)
    if spec is None:
        return 0
    scratch_bytes = 2 * spec.scratch_rows * kvc.page_shard_scratch_row_bytes()
    if include_mtp:
        if (
            kvc.is_draft_worker
            or kvc.spec_algorithm != SpeculativeAlgorithm.EAGLE
            or len(kvc.draft_runners) != 1
            or int(kvc.draft_runners[0].layer_info.num_effective_layers) <= 0
            or get_spec().enable_multi_layer_eagle
        ):
            raise ValueError(
                "MTP scratch budgeting requires a target with one EAGLE MTP runner."
            )
        scratch_bytes *= 2
    return scratch_bytes
