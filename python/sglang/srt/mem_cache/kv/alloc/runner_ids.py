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
"""Turns the KV ids stored in `req_to_token` into ids attention kernels can use.

A KV slot can be named in two id spaces:

  * **virtual** - what `req_to_token` stores. Keeps naming the same logical
    slot even after the pool moves data around.
  * **physical** - where that slot sits in the pool right now, which is also
    what a kernel indexes the per-layer K/V views with ("kernel-facing" in
    older names means the same id).

The two coincide on a plain pool, so nothing here does any work there.

A pool can hold several sub-pools (full attention, sliding window), each with
its own physical ids and named by an `IdSpace` (`space`). Writes are translated
once per sub-pool, by the iteration's `IterationIds` or its fused producer.
A read is translated exactly once, by the readers below or a captured gather
using the `IdSpace`'s live mapping. The
plan's read table exists only once a table reader asks for it (`read_table`,
`copy_page_table`), built into that reader's own capture-stable table when it
is the first; later readers take it, earlier ones translate in their own
gather. The readers answer "what do I gather from, and which row is mine?"
with a `ReadTable`:

    ids[row_ids[b], pos]

    plain pool    : ids = req_to_token, row_ids = req_pool_indices (those very
                    objects - no copy, no kernel)
    shared table  : ids = the plan's array of physical page ids,
                    row_ids = arange(batch_size)
    no table      : ids = req_to_token, row_ids = req_pool_indices, and
                    v2p = the sub-pool's page table, applied by the gather

Backends call their own copy a *page table* (fa3) or a *block table*
(trtllm); here it is the **index table**. `read_source` serves a gather
kernel, `pack_read_stream` a CSR stream, and `read_table` / `copy_page_table`
a page-table kernel.

Converting only ever rewrites the page number and keeps the in-page offset, so
one page-granular table serves both kinds of consumer: a block-table backend
uses its rows as-is, and one that wants flat per-token ids rebuilds them as

    token_id = entry * entry_page_size + pos % entry_page_size

The one translation outside a plan is DCP's read production
(`translate_dcp_read_ids`): which ids a rank reads is only known where the
DCP index kernels select them.
"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.kv_indices import (
    create_flashinfer_kv_indices_triton,
    spec_kv_index_token_blocks,
)
from sglang.kernels.ops.kvcache.kv_read_table import (
    build_kv_read_table,
    build_kv_read_table_packed,
)
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.dcp.layout import localize_dcp_indices
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind, state_id_space
from sglang.srt.mem_cache.kv.alloc.iteration_ids import (
    IterationIds,
    pad_with_sink,
    window_read_extent,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu

_is_npu = is_npu()


def _localized(name: str, space: IdSpace, localize) -> IdSpace:
    """``space`` behind an NPU DCP rank's localization of the write window."""
    if name == IdSpaceKind.FULL:
        return IdSpace(key=(IdSpaceKind.FULL, "dcp-rank-local"), write=localize)
    to_space = space.write
    return msgspec.structs.replace(space, write=lambda ids: to_space(localize(ids)))


def _target_swa_space(token_to_kv_pool_allocator) -> IdSpace:
    """The id space of a draft pool whose rows are the target's sliding-window
    ids: the target's own SWA space (same key and write), so a plan translates
    the window once for the target's SWA layers and the draft alike."""
    if (
        token_to_kv_pool_allocator is None
        or not token_to_kv_pool_allocator.has_window_pool
    ):
        raise ValueError(
            "SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV: the draft pool follows the "
            "target's SWA ids, but the target allocator "
            f"({type(token_to_kv_pool_allocator).__name__}) has no SWA pool."
        )
    if token_to_kv_pool_allocator.hands_out_virtual_ids or getattr(
        token_to_kv_pool_allocator, "swa_req_ring", False
    ):
        raise ValueError(
            "SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV needs the paged full->SWA "
            "mapping; the per-request SWA ring and the unified pool have none."
        )
    space = (
        token_to_kv_pool_allocator.get_kvcache()
        .id_spaces()
        .get(IdSpaceKind.SLIDING_WINDOW)
    )
    if space is None:
        raise ValueError(
            "SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV: the target pool has no paged "
            "sliding-window sub-pool."
        )
    return space


def _window_metadata_builders(backend, via: tuple = ()) -> list:
    """The backends that build window metadata for `backend`'s forwards, each
    with the wrappers it is reached through; their window capacity binds."""
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    steps = getattr(backend, "attn_backends", None)
    if steps is not None:
        builders = [b for step in steps for b in _window_metadata_builders(step, via)]
        if isinstance(backend, AttentionBackend):
            builders.append((backend, via))
        return builders
    children_of = getattr(backend, "window_capacity_children", None)
    children = [c for c in (children_of() if children_of else ()) if c is not None]
    if children:
        inner = via + (type(backend).__name__,)
        return [
            b for child in children for b in _window_metadata_builders(child, inner)
        ]
    return [(backend, via)]


def check_window_capacity(window_sub_pools, backend) -> None:
    """Refuse a backend some of whose window metadata builders read fewer
    window sub-pools than the runner's layers attend through."""
    for builder, via in _window_metadata_builders(backend):
        if len(window_sub_pools) > builder.max_window_sub_pools:
            reached = f" (behind {' > '.join(via)})" if via else ""
            # Layers of another window would take the bound window's ids.
            raise NotImplementedError(
                f"this runner's layers attend through window sub-pools "
                f"{list(window_sub_pools)}, but {type(builder).__name__}"
                f"{reached} reads at most {builder.max_window_sub_pools} per "
                "runner; layers with windows of different lengths need a "
                "backend that builds window metadata per window sub-pool"
            )


class ReadTable(msgspec.Struct, frozen=True):
    """What one batch gathers from, and how its entries become the ids a
    kernel reads: lane ``b``'s entry ``j`` is ``ids[row_ids[b] * row_stride +
    j // entry_page_size]``, expanded to tokens when an entry is a page, then
    mapped through ``v2p`` (page-granular, at the `RunnerIds`' page size) when
    one is given. A gather kernel executes exactly this; it never decides
    whether or how to translate."""

    ids: torch.Tensor  # 2-D array of KV ids to gather from
    row_ids: torch.Tensor  # which row belongs to batch lane b
    row_stride: int  # stride between rows of `ids`, in elements
    entry_page_size: int  # what one entry covers: 1 = a token, N = a page of N
    is_translated: bool  # the ids a gather yields are physical
    # Virtual rows a gather translates on the way out (no shared table this
    # iteration); None when the entries are already what the kernel reads.
    v2p: Optional[torch.Tensor] = None


class RunnerIds:
    """Built once per ModelRunner."""

    def __init__(
        self,
        *,
        req_to_token: torch.Tensor,
        token_to_kv_pool_allocator,
        token_to_kv_pool,
        page_size: int,
        device: str,
        is_draft_worker: bool = False,
    ):
        self.req_to_token = req_to_token
        self.page_size = page_size
        self.device = device

        is_unified_target = (
            token_to_kv_pool_allocator is not None
            and token_to_kv_pool_allocator.hands_out_virtual_ids
            and token_to_kv_pool_allocator.get_kvcache() is token_to_kv_pool
        )
        # A fused draft's pool views the target's sub-pools: it shares the
        # target's allocator, and its writes take that allocator's physical ids.
        self.is_fused_draft = (
            not is_unified_target
            and token_to_kv_pool_allocator is not None
            and token_to_kv_pool_allocator.hands_out_virtual_ids
            and token_to_kv_pool.requires_physical_write_loc
        )
        self.is_translating = is_unified_target or self.is_fused_draft
        # Keyed by sub-pool name; a runner reads the token sub-pools its pool
        # routes layers to. A consumer outside an iteration's plan maps ids as
        # the pool does (`_call_spaces`): only an NPU DCP target's plan
        # localizes its writes.
        self._spaces: Dict[str, IdSpace] = {}
        self.window_sub_pools: Tuple[str, ...] = ()
        # The sub-pool playing each attention role this runner's pool names
        # by role: the one place a role becomes a sub-pool name. Id spaces are
        # keyed by sub-pool name only.
        self._role_sub_pools: Dict[str, str] = {}
        self._call_spaces: Optional[Dict[str, IdSpace]] = None
        if self.is_translating:
            if is_cp_sharded_padded():
                # Translated ids skip the sharded projection and rank filter below.
                raise ValueError(
                    "A sharded --cp-kv-layout does not support --enable-unified-memory."
                )
            alloc = token_to_kv_pool_allocator
            plan = alloc.plan
            drafts = (
                set()
                if plan is None or plan.fused_draft is None
                else set(plan.fused_draft.new_bands)
            )
            # The window sub-pools this runner's layers read; a backend bound to
            # the runner must serve them all (`bind_and_verify_backends`).
            if is_unified_target and plan is not None:
                self.window_sub_pools = tuple(
                    sorted({s.name for s in plan.windows()} - drafts)
                )
            # A target's and a fused draft's pool both name the sub-pool
            # playing the sliding-window role: the target's primary window, or
            # the window host a draft's backend rail reads.
            window = token_to_kv_pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW)
            if window is not None:
                self._role_sub_pools[IdSpaceKind.SLIDING_WINDOW] = window.name
            self._capture_page_size = alloc.page_size
            self._translate_full = alloc.translate_kv_loc
            # DCP read ids stay WIDENED to the consumer: selecting this rank's
            # share changes the length, so only the production site can do it.
            self.defer_read_translate = get_parallel().attn_dcp_size > 1
            # Keyed by the allocator, which owns the tables: a fused draft's
            # runner shares the target's sub-pools, and so their keys. A fused
            # draft reads the ones its own pool routes layers to.
            alloc_spaces = alloc.id_spaces(defer_reads=self.defer_read_translate)
            self._capture_token_capacity = (
                alloc_spaces[IdSpaceKind.FULL].table.numel() * alloc.page_size
            )
            # A fused draft's write ids are the owner's virtual ids, whichever
            # sub-pools its layers read.
            if is_unified_target:
                self._spaces = alloc_spaces
            else:
                router = token_to_kv_pool.layer_router
                self._spaces = {IdSpaceKind.FULL: alloc_spaces[IdSpaceKind.FULL]}
                for sub_pool in router.sub_pools():
                    self._spaces[sub_pool.name] = alloc_spaces[
                        router.storage_name(sub_pool.name)
                    ]
            if self.is_fused_draft:
                from sglang.srt.mem_cache.kv.alloc.id_space import ReplicatedTokenIds

                replicas = max(
                    token_to_kv_pool.layer_router.view(p.name).token_replicas
                    for p in token_to_kv_pool.layer_router.sub_pools()
                )
                if replicas > 1:
                    # FULL also supplies capture metadata for window-only heads.
                    owner_ids = ReplicatedTokenIds(
                        alloc.full_attn_allocator.ids, replicas
                    )
                    self._spaces[IdSpaceKind.FULL] = owner_ids.space(
                        alloc_spaces[IdSpaceKind.FULL].key
                    )
                    self.defer_read_translate = False
                for sub_pool in token_to_kv_pool.layer_router.sub_pools():
                    name = sub_pool.name
                    view = token_to_kv_pool.layer_router.view(name)
                    if view.token_replicas > 1:
                        band = (
                            alloc.full_attn_allocator
                            if name == alloc.roles.owner
                            else alloc.window_allocators[
                                token_to_kv_pool.layer_router.storage_name(name)
                            ]
                        )
                        replicated = ReplicatedTokenIds(band.ids, view.token_replicas)
                        self._spaces[name] = replicated.space(self._spaces[name].key)
                        self.defer_read_translate = False
            if not is_unified_target:
                # The window sub-pools this runner's layers read: a backend
                # bound to it must serve them all, as for the target.
                self.window_sub_pools = tuple(
                    sorted(
                        p.name
                        for p in token_to_kv_pool.layer_router.sub_pools()
                        if p.window is not None
                    )
                )
            self._full_v2p_table = self._spaces[IdSpaceKind.FULL].table
        else:
            self._capture_page_size = page_size
            self._full_v2p_table = None
            self._translate_full = None
            self.defer_read_translate = False
            band = getattr(token_to_kv_pool, "follows_target_window", None)
            if band is not None:
                # The pool's rows are a target band's: its full ids are the band's.
                self._spaces = {
                    IdSpaceKind.FULL: token_to_kv_pool_allocator.window_id_space(band)
                }
            elif getattr(token_to_kv_pool, "follows_target_swa_ids", False):
                self._spaces = {
                    IdSpaceKind.FULL: _target_swa_space(token_to_kv_pool_allocator)
                }
            else:
                self._spaces = token_to_kv_pool.id_spaces()
            parallel = get_parallel()
            if _is_npu and parallel.dcp_enabled and not is_draft_worker:
                # An NPU DCP target writes its rank's share of the window in
                # rank-local slots (-1: another rank's); the scheduler,
                # `req_to_token` and the replicated draft pool keep the
                # allocator-global ones the window is planned in.
                localize = functools.partial(
                    localize_dcp_indices,
                    dcp_size=parallel.dcp_size,
                    dcp_rank=parallel.dcp_rank,
                    interleave_size=page_size,
                )
                self._call_spaces = self._spaces
                self._spaces = {
                    name: _localized(name, space, localize)
                    for name, space in self._spaces.items()
                }
            elif is_cp_sharded_padded():
                # Keep the plan's global rows; each sub-pool writes only owned pages.
                strategy = get_cp_strategy()
                c, p = strategy.cp_size, page_size

                def localize(ids):
                    shifted = ids.to(torch.int64) + (c - 1) * p
                    local = (shifted // (c * p)) * p + shifted % p
                    return torch.where(
                        (ids > 0) & ((shifted // p) % c == strategy.cp_rank),
                        local,
                        0,
                    )

                self._call_spaces = self._spaces
                self._spaces = {
                    name: _localized(name, space, localize)
                    for name, space in self._spaces.items()
                }

        self._token_to_kv_pool_allocator = token_to_kv_pool_allocator

        # The row ids of a translated table: needed where this runner
        # translates, or one of its sub-pools translates reads (a static
        # target's window band).
        self._rows: Optional[torch.Tensor] = (
            torch.arange(req_to_token.shape[0], dtype=torch.int64, device=device)
            if self.is_translating
            or any(space.read_v2p is not None for space in self._spaces.values())
            else None
        )

    def sub_pool_name(self, kind: str) -> str:
        """The sub-pool ``kind`` names: a role (the window storage of a backend
        with one window rail) resolved to the sub-pool playing it, a sub-pool
        name as it is."""
        return self._role_sub_pools.get(kind, kind)

    def space(self, kind: str) -> Optional[IdSpace]:
        """How this runner's ``kind`` sub-pool (a role or a sub-pool name)
        names the iteration's slots, or None when its pool has no such
        sub-pool."""
        return self._spaces.get(self.sub_pool_name(kind))

    def has_space(self, space: Optional[IdSpace]) -> bool:
        """Whether one of this runner's sub-pools is named by ``space``."""
        return space is not None and any(
            own.key == space.key for own in self._spaces.values()
        )

    def ids_in(self, kind: str, virtual_ids: torch.Tensor) -> torch.Tensor:
        """``virtual_ids`` as this runner's ``kind`` sub-pool indexes them, for
        a consumer outside an iteration's plan (a static pool's per-call read,
        a transfer). Reads inside an iteration take the plan's tables."""
        spaces = self._spaces if self._call_spaces is None else self._call_spaces
        return spaces[self.sub_pool_name(kind)].ids(virtual_ids)

    @functools.cached_property
    def _state_spaces(self) -> Dict[str, IdSpace]:
        # State slots live in the request table every runner of the scheduler
        # shares, handed out by the allocator they share, whatever pool this
        # runner's token reads go through.
        alloc = self._token_to_kv_pool_allocator
        return {} if alloc is None else alloc.state_id_spaces()

    def state_ids(self, sub_pool: str) -> IdSpace:
        """How the state sub-pool ``sub_pool`` indexes the slot ids the
        request table holds: identity, or one gather through its ``read_v2p``."""
        return state_id_space(self._state_spaces, sub_pool)

    def request_ids(self) -> IdSpace:
        """How request-scoped payload indexes request rows: through the request
        sub-pool's units under unified memory (one gather through its
        ``read_v2p``), else as they are."""
        alloc = self._token_to_kv_pool_allocator
        spaces = {} if alloc is None else alloc.request_id_spaces()
        assert len(spaces) <= 1, "request payload lives in one request sub-pool"
        return next(iter(spaces.values()), IdSpace(key=("request", None)))

    @property
    def window_storage(self) -> str:
        """The sub-pool a one-rail backend's window layers read and write: the
        sliding-window role's, else full when the window layers are stored there."""
        if self.space(IdSpaceKind.SLIDING_WINDOW) is not None:
            return self.sub_pool_name(IdSpaceKind.SLIDING_WINDOW)
        return IdSpaceKind.FULL.value

    def write_ids(
        self, forward_batch, kind: IdSpaceKind = IdSpaceKind.FULL
    ) -> Optional[torch.Tensor]:
        """The ids ``forward_batch`` writes in this runner's ``kind`` sub-pool,
        taken from its plan and padded with the sink to its `out_cache_loc`'s
        length (a padded batch, a captured graph's buffer). None when there is
        no write loc or no such sub-pool."""
        plan = getattr(forward_batch, "iteration_ids", None)
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if plan is None or out_cache_loc is None:
            return None
        ids = plan.write_ids(
            self, kind=kind, cols=getattr(forward_batch, "iteration_cols", None)
        )
        return pad_with_sink(ids, out_cache_loc.shape[0])

    def capture_token_capacity(self, max_token_pool_size: int) -> int:
        """Host capture rows are indexed by request-token IDs, not kernel IDs.

        Unified IDs span the whole virtual table even when admission is capped.
        DCP widens allocator pages; the runner's page size stays physical.
        """
        if self.is_translating:
            return self._capture_token_capacity
        capacity = max_token_pool_size + self.page_size
        if (allocator := self._token_to_kv_pool_allocator) is not None:
            # DCP and KV sharding number slots over every rank's pool, past
            # one reserved page per shard.
            reserved = page_interleave_shard_size(allocator) * allocator.page_size
            capacity = max(capacity, allocator.size + reserved)
        return capacity

    # -- the iteration's plan --------------------------------------------------

    def plan(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        write_virtual: Optional[torch.Tensor],
        read_extent: int = 0,
        write_slots: Optional[torch.Tensor] = None,
        translated_writes: Optional[Dict[IdSpaceKind, torch.Tensor]] = None,
    ) -> IterationIds:
        """This iteration's ids, translated once. ``write_virtual`` is the
        iteration's write window (``[batch, window]`` flattened when its
        forwards write columns of it); ``read_extent`` is how far past
        ``seq_lens`` the iteration's reads reach. ``write_slots`` replaces
        ``write_virtual`` for a runner's own buffer (`bind_runner_slots`).
        ``translated_writes`` supplies physical outputs already computed by
        the producer, keyed by this source's sub-pools."""
        return IterationIds(
            source=self,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            write_virtual=write_virtual,
            read_extent=read_extent,
            write_slots=write_slots,
            translated_writes=translated_writes,
        )

    def plan_uniform_extend(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        width: int,
        positions_out: Optional[torch.Tensor] = None,
        anchor_src: Optional[torch.Tensor] = None,
        anchor_out: Optional[torch.Tensor] = None,
    ) -> IterationIds:
        """Gather one fixed-width speculative window, translating at its producer.

        The virtual window stays available for accept/reclaim bookkeeping;
        draft, target and direct writers share the physical outputs. DCP and
        non-CUDA devices retain the plan's ordinary write translation.
        """
        from sglang.kernels.ops.speculative.cache_locs import (
            assign_extend_cache_locs_uniform_func,
        )

        translated = None
        mappings = {}
        if req_pool_indices.is_cuda and self.reads_are_translated:
            translated = {}
            for kind in (IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW):
                space = self.space(kind)
                if space is not None and space.read_v2p is not None:
                    mappings[kind] = space.read_mapping()
                    translated[kind] = torch.empty(
                        req_pool_indices.numel() * width,
                        dtype=torch.int64,
                        device=req_pool_indices.device,
                    )
        writes = translated or {}
        virtual = assign_extend_cache_locs_uniform_func(
            req_pool_indices=req_pool_indices,
            req_to_token=self.req_to_token,
            start_offset=seq_lens,
            batch_size=req_pool_indices.numel(),
            draft_token_num=width,
            device=req_pool_indices.device,
            full_v2p=mappings.get(IdSpaceKind.FULL),
            swa_v2p=mappings.get(IdSpaceKind.SLIDING_WINDOW),
            full_out=writes.get(IdSpaceKind.FULL),
            swa_out=writes.get(IdSpaceKind.SLIDING_WINDOW),
            page_size=self.page_size,
            positions_out=positions_out,
            anchor_src=anchor_src,
            anchor_out=anchor_out,
        )
        return self.plan(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            write_virtual=virtual,
            read_extent=width,
            translated_writes=translated,
        )

    def own_plan(self, forward_batch, *, runner_slots: bool = False) -> IterationIds:
        """The plan of a forward that is its own iteration, from its own
        fields: its ``out_cache_loc`` is the write window (virtual, or with
        ``runner_slots`` a runner's own buffer), and its reads reach
        `window_read_extent` past its lengths."""
        write_ids = forward_batch.out_cache_loc
        seq_lens = getattr(forward_batch, "seq_lens", None)
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        encoder_lens = getattr(forward_batch, "encoder_lens", None)
        if (
            encoder_lens is not None
            and seq_lens is not None
            and self.reads_are_translated
        ):
            # An encoder-decoder row holds its encoder tokens ahead of the
            # decoder's, and its self-attention reads past `seq_lens`.
            seq_lens = seq_lens + encoder_lens
            encoder_lens_cpu = getattr(forward_batch, "encoder_lens_cpu", None)
            seq_lens_cpu = (
                None
                if seq_lens_cpu is None or encoder_lens_cpu is None
                else seq_lens_cpu + torch.tensor(encoder_lens_cpu).to(seq_lens_cpu)
            )
        return self.plan(
            req_pool_indices=getattr(forward_batch, "req_pool_indices", None),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            write_virtual=None if runner_slots else write_ids,
            write_slots=write_ids if runner_slots else None,
            read_extent=window_read_extent(
                getattr(forward_batch, "forward_mode", None),
                getattr(forward_batch, "spec_info", None),
                write_ids,
                getattr(forward_batch, "batch_size", 0),
            ),
        )

    def bind_runner_slots(self, forward_batch) -> None:
        """Bind a batch a runner builds over its own buffers, to capture a
        graph or to warm up with. Its write ids are the runner's buffer, used
        as it is; its reads plan over the runner's own rows and lengths."""
        self.own_plan(forward_batch, runner_slots=True).bind(forward_batch, self)

    def build_iteration_table(
        self,
        plan: IterationIds,
        space: IdSpace,
        *,
        rows: Optional[int],
        previous: Optional[ReadTable],
        into: Optional[torch.Tensor] = None,
    ) -> ReadTable:
        """Build ``plan``'s page table in ``space`` for `IterationIds.read_table`:
        the passthrough where reads stay virtual, else one build over ``[0,
        seq_lens + read_extent)``. Rows past the plan's batch read the sink; a
        request wider than ``previous`` copies its rows rather than translating
        again. ``into``, the asking reader's capture-stable table, is built in
        place when wide enough and then serves as the plan's table."""
        if space.read_v2p is None:
            return self._passthrough_table(plan.req_pool_indices)
        bs = int(plan.req_pool_indices.numel())
        rows = max(bs, rows or 0)
        if previous is not None:
            out = torch.zeros(
                (rows, previous.ids.shape[1]), dtype=torch.int32, device=self.device
            )
            out[: previous.ids.shape[0]].copy_(previous.ids)
        else:
            row_pages = -(-self.req_to_token.shape[1] // self.page_size)
            slc = plan.seq_lens_cpu
            if slc is not None and slc.numel() > 0:
                max_seq = int(slc.max()) + plan.read_extent
                width = min(max(-(-max_seq // self.page_size), 1), row_pages)
            elif into is not None:
                # No host lengths: a row's speculative headroom outruns the
                # captured table, which is as wide as its graph reads.
                width = min(into.shape[1], row_pages)
            else:
                width = row_pages
            # `zero_tail` writes the sink past each live prefix, so neither a
            # reused `into` nor an `empty` table keeps stale columns.
            if into is not None and into.shape[0] >= rows and into.shape[1] >= width:
                out = into[:rows, :width]
            else:
                out = torch.empty((rows, width), dtype=torch.int32, device=self.device)
            if rows > bs:
                out[bs:].zero_()
            build_kv_read_table(
                req_to_token=self.req_to_token,
                req_pool_indices=plan.req_pool_indices,
                seq_lens=plan.seq_lens,
                v2p=space.read_mapping(),
                page_size=self.page_size,
                max_pages=width,
                out=out,
                zero_tail=True,
                seq_len_delta=plan.read_extent,
            )
        return ReadTable(
            ids=out,
            row_ids=self._rows[:rows],
            row_stride=out.stride(0),
            entry_page_size=self.page_size,
            is_translated=True,
        )

    # -- readers ---------------------------------------------------------------

    def _reads_translated(self, kind: IdSpaceKind) -> bool:
        space = self.space(kind)
        return space is not None and space.read_v2p is not None

    def read_source(
        self,
        plan: IterationIds,
        *,
        req_pool_indices: torch.Tensor,
        bs: int,
        kind: IdSpaceKind = IdSpaceKind.FULL,
    ) -> ReadTable:
        """The row source a gather kernel reads lane ``b``'s ``kind`` ids from:
        the plan's table once a table reader has had it built, else the virtual
        `req_to_token` rows with ``v2p`` for the kernel's gather to apply (no
        table is built for it). The plain `req_to_token` passthrough where
        reads stay virtual (a static pool, or DCP)."""
        if not self._reads_translated(kind):
            return self._passthrough_table(req_pool_indices)
        if plan.has_read_table(kind, reader=self):
            return self._plan_table(plan, kind=kind, rows=bs)
        return ReadTable(
            ids=self.req_to_token,
            row_ids=req_pool_indices,
            row_stride=self.req_to_token.stride(0),
            entry_page_size=1,
            is_translated=True,
            v2p=self.space(kind).read_mapping(),
        )

    def read_table(
        self,
        plan: IterationIds,
        *,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        rows: Optional[int] = None,
    ) -> ReadTable:
        """The plan's ``kind`` page table, exactly ``rows`` rows when given
        (lanes past the plan's batch read the sink); the ``req_to_token``
        passthrough where reads stay virtual (a static or private pool, or DCP,
        where the producing kernel selects this rank's share)."""
        if self._reads_translated(kind):
            return self._plan_table(plan, kind=kind, rows=rows)
        return self._passthrough_table(plan.req_pool_indices)

    def _plan_table(
        self,
        plan: IterationIds,
        *,
        kind: IdSpaceKind,
        rows: Optional[int] = None,
        into: Optional[torch.Tensor] = None,
    ):
        assert plan.is_read_by(self), (
            "a translating reader must read through the plan of its own "
            "req_to_token rows"
        )
        return plan.read_table(kind=kind, rows=rows, into=into, reader=self)

    def _passthrough_table(self, req_pool_indices: torch.Tensor) -> ReadTable:
        return ReadTable(
            ids=self.req_to_token,
            row_ids=req_pool_indices,
            row_stride=self.req_to_token.stride(0),
            entry_page_size=1,
            is_translated=False,
        )

    def pack_read_stream(
        self,
        plan: IterationIds,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        indptr: torch.Tensor,
        out: torch.Tensor,
        kv_start_idx: Optional[torch.Tensor] = None,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        token_mapping: Optional[torch.Tensor] = None,
        num_token_blocks: Optional[int] = 1,
        kv_lens_sum: Optional[int] = None,
    ) -> bool:
        """Fill ``out``'s CSR rows with the ``kind`` ids a paged wrapper plans
        over; return whether they are physical. Packed from the plan's table
        once a table reader has had it built, else gathered and translated
        straight into ``out``. ``False`` means still-VIRTUAL full-attention ids
        (a static pool, or DCP) for the caller to finish; a static SWA pool can
        fuse its full->swa table into the gather as ``token_mapping``.
        ``num_token_blocks`` tiles each request's gather over that many
        programs (any count is correct); ``None`` sizes it here with
        ``spec_kv_index_token_blocks`` from ``kv_lens_sum``, the batch's
        host-int length sum (an upper bound on the longest row; ``None``
        falls back to the table width). The packed-table build path has its
        own parallelism and ignores the count."""
        bs = int(seq_lens.numel())
        if num_token_blocks is None:
            num_token_blocks = spec_kv_index_token_blocks(
                table_width=self.req_to_token.size(1),
                kv_lens_sum=kv_lens_sum,
                batch_size=bs,
            )
        if self._reads_translated(kind) and not plan.has_read_table(kind, reader=self):
            assert plan.is_read_by(self), (
                "a translating reader must read through the plan of its own "
                "req_to_token rows"
            )
            # `seq_lens` sizes the batch: a caller may hold a wider
            # req_pool_indices (a padded graph buffer), whose extra lanes have
            # no length to bound.
            assert req_pool_indices.numel() >= bs, (
                f"pack_read_stream: {bs} stream lanes, "
                f"{req_pool_indices.numel()} request rows"
            )
            build_kv_read_table_packed(
                req_to_token=self.req_to_token,
                req_pool_indices=req_pool_indices[:bs],
                seq_lens=seq_lens,
                v2p=self.space(kind).read_mapping(),
                indptr=indptr,
                page_size=self.page_size,
                max_tokens=out.numel(),
                out=out,
                kv_start_idx=kv_start_idx,
            )
            return True
        # The plan's table or a passthrough: the entries are the stream's ids.
        src = self.read_source(
            plan, req_pool_indices=req_pool_indices, bs=bs, kind=kind
        )
        assert src.v2p is None, "pack_read_stream: a table-less translating read"
        assert token_mapping is None or not src.is_translated
        create_flashinfer_kv_indices_triton[(bs, num_token_blocks)](
            src.ids,
            src.row_ids[:bs],
            seq_lens,
            indptr,
            kv_start_idx,
            out,
            src.row_stride,
            ENTRY_PAGE_SIZE=src.entry_page_size,
            TOKEN_BLOCK_PARALLEL=num_token_blocks > 1,
            token_mapping=token_mapping,
        )
        return src.is_translated or token_mapping is not None

    def copy_page_table(
        self,
        plan: IterationIds,
        *,
        out: torch.Tensor,
        kind: IdSpaceKind = IdSpaceKind.FULL,
    ) -> None:
        """Fill ``out``, a captured graph's page table (padded lanes read the
        sink), with the plan's ``kind`` table. The plan's first table reader
        builds straight into ``out``, which then serves as the plan's table; a
        later one copies it. Columns past the plan's width keep stale values,
        which kernels never read past their own lengths."""
        assert self._reads_translated(kind), (
            "copy_page_table: reads stay virtual here (a non-unified pool, or "
            "DCP, where the caller selects this rank's share itself)"
        )
        rows = out.shape[0]
        first = not plan.has_read_table(kind, reader=self)
        table = self._plan_table(
            plan, kind=kind, rows=rows, into=out if first else None
        )
        if table.ids.data_ptr() == out.data_ptr():
            return  # built in place, or this very buffer is the plan's table
        width = min(out.shape[1], table.ids.shape[1])
        out[:, :width].copy_(table.ids[:rows, :width])

    # -- dispositions ----------------------------------------------------------

    @property
    def reads_are_translated(self) -> bool:
        """Whether a read this runner_ids fills comes out physical. False
        on a non-unified pool, and under DCP, where the ids stay VIRTUAL for
        ``translate_dcp_read_ids`` to finish."""
        return self._reads_translated(IdSpaceKind.FULL)

    @property
    def full_v2p_table(self) -> Optional[torch.Tensor]:
        """The full-attention virtual->physical PAGE table, or None when this
        pool needs no translation.

        For the DCP page-table builders, whose gather is over a rank's cyclic
        slice rather than a row prefix, so a plan's row-prefix table cannot
        serve them.
        """
        space = self.space(IdSpaceKind.FULL)
        if space is not None and space.prepare_read is not None:
            space.prepare_read()
        return self._full_v2p_table

    def bind_and_verify_backends(self, backends) -> None:
        """Boot: make every reachable backend carry THIS runner_ids.

        Model-layer producers read it off `get_attn_backend()`, so an unset
        attribute is an unreachable hook, not "no translation needed".
        """
        for backend in backends:
            if backend is None:
                continue
            check_window_capacity(self.window_sub_pools, backend)
            if backend.runner_ids is None:
                backend.runner_ids = self
                continue
            assert backend.runner_ids is self, (
                f"{type(backend).__name__} carries a RunnerIds that is "
                "not this runner's. A wrapper must forward the inner backend's "
                "copy, not build its own."
            )

    def bind_own_plan(self, forward_batch) -> None:
        """Bind a batch built outside `ForwardBatch.init_new` that is its own
        iteration to a plan of its own fields (`own_plan`). A forward that
        shares its iteration's window takes that plan instead."""
        self.own_plan(forward_batch).bind(forward_batch, self)

    # -- DCP read production ---------------------------------------------------

    @property
    def needs_read_translate(self) -> bool:
        """Whether `translate_dcp_read_ids` is anything but the identity, so a
        hot path can skip the call rather than round-trip a no-op copy."""
        return self.is_translating or get_parallel().attn_dcp_size > 1

    def translate_dcp_read_ids(self, widened_ids: torch.Tensor) -> torch.Tensor:
        """Widened logical READ ids -> physical ids, for either pool.

        The one hook every DCP read-index production site calls; on a static
        pool `widened // dcp_size` IS the whole virtual->physical translation.
        """
        dcp_size = get_parallel().attn_dcp_size
        if dcp_size > 1:
            widened_ids = widened_ids // dcp_size
        if not self.is_translating:
            return widened_ids
        return self._translate_full(widened_ids)
