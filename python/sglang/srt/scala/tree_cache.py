# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA prefix cache: the unified radix tree with host page ownership.

A SCALA allocator frees device rows only together with the host pages that
own them, and never reads a device tensor to find them.  The tree therefore
keeps, next to each node's device value, the tuple of allocator pages behind
it (``metadata["scala_pages"]`` of the node's FULL record), and every free it
issues names its pages:

    request rows   ``free_kv_row`` reads them from the request's page list;
    insert overlap the incoming request's pages for the duplicated range;
    eviction       the evicted node's pages.

Importing this module registers the cache under ``SCALA_RADIX_BACKEND``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.mem_cache.allocator.base import scala_ledger_of
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InsertParams,
    InsertResult,
)
from sglang.srt.mem_cache.kv.advance import coalesce_ranges
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TREE_WINDOW
from sglang.srt.mem_cache.registry import (
    TreeCacheBuildContext,
    create_unified_radix_cache,
    get_radix_cache_factory,
    register_radix_cache_backend,
)
from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentDeviceSlot
from sglang.srt.mem_cache.unified_cache.component_type import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.components.base import EvictLayer
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    select_tree_core_backend,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.scala.membership import (
    free_row_ranges,
    replace_request_pages_after_radix_insert,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req, ReqKvInfo
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId

SCALA_RADIX_BACKEND = "scala"

_PAGES = "scala_pages"
_NODE_WITHOUT_PAGES = "SCALA unified radix node is missing host page metadata"


class ScalaFullComponent(FullComponent):
    """The FULL component of a SCALA tree: nodes carry their host pages."""

    def __init__(self, cache, params, slot):
        super().__init__(cache, params, slot)
        # Device values on their way to the allocator and the pages that own
        # them, by tensor identity; holding the tensor keeps its id unique.
        self._owners: dict[int, tuple[torch.Tensor, tuple[int, ...]]] = {}
        # Page list and last slot of the request being checkpointed, as they
        # were before its insert.
        self._pending: Optional[tuple[tuple[int, ...], Optional[int]]] = None

    @property
    def _page_size(self) -> int:
        return self.cache.token_to_kv_pool_allocator.page_size

    def _insert_pages(
        self, params: InsertParams, key_start: int, key_stop: int
    ) -> tuple[int, ...]:
        pages = params.scala_pages
        if pages is None:
            raise RuntimeError("SCALA insert is missing host page metadata")
        page_size = self._page_size
        if key_start % page_size or key_stop % page_size:
            raise RuntimeError(
                "SCALA insert range is not page-aligned: "
                f"range=[{key_start}, {key_stop}), page_size={page_size}"
            )
        owners = tuple(pages[key_start // page_size : key_stop // page_size])
        if len(owners) != (key_stop - key_start) // page_size:
            raise RuntimeError(
                "SCALA insert page metadata is incomplete: "
                f"range=[{key_start}, {key_stop}), pages={pages}"
            )
        return owners

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        cache_len = super().prepare_for_caching_req(
            req=req,
            insert_params=insert_params,
            token_ids_len=token_ids_len,
            is_finished=is_finished,
        )
        pages = tuple(req.kv.scala_kv_pages)
        insert_params.scala_pages = pages
        self._pending = (pages, req.kv.scala_last_kv_slot)
        return cache_len

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        super().cleanup_after_caching_req(
            req,
            is_finished=is_finished,
            insert_result=insert_result,
            insert_params=insert_params,
        )
        pending, self._pending = self._pending, None
        if insert_result is None or pending is None:
            return
        # The row now reads the tree's rows for the inserted prefix; the page
        # list follows it, so the request's next free names only its own pages.
        page_size = self._page_size
        matched = self.cache.path_scala_pages(insert_result.last_device_node)
        previous_pages, previous_last_slot = pending
        replace_request_pages_after_radix_insert(
            req,
            matched_pages=matched,
            new_prefix_len=len(matched) * page_size,
            previous_pages=previous_pages,
            previous_last_slot=previous_last_slot,
            page_size=page_size,
        )

    def commit_insert_component_data(
        self,
        node: UnifiedTreeNode,
        is_new_leaf: bool,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        super().commit_insert_component_data(
            node=node,
            is_new_leaf=is_new_leaf,
            params=params,
            result=result,
            cache_actions=cache_actions,
        )
        if is_new_leaf:
            start = result.prefix_len
            node.component_data[self.component_type].metadata[_PAGES] = (
                self._insert_pages(params, start, start + len(node.key))
            )

    def update_component_on_insert_overlap(
        self,
        node: UnifiedTreeNode,
        prefix_len: int,
        total_prefix_len: int,
        value_slice: torch.Tensor,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> int:
        # Claim the duplicate rows here, with their owners; returning their
        # start keeps the tree core from freeing them without page ids.
        dup_start = max(0, params.prev_prefix_len - total_prefix_len)
        if dup_start < prefix_len:
            dup = value_slice[dup_start:prefix_len]
            pages = self._insert_pages(
                params, total_prefix_len + dup_start, total_prefix_len + prefix_len
            )
            self._owners[id(dup)] = (dup, pages)
            cache_actions.append(
                FreeComponentDeviceSlot([dup], component_type=self.component_type)
            )
        return min(dup_start, prefix_len)

    def redistribute_on_node_split(
        self, new_parent: UnifiedTreeNode, child: UnifiedTreeNode
    ):
        super().redistribute_on_node_split(new_parent=new_parent, child=child)
        ct = self.component_type
        child_cd = child.component_data[ct]
        pages = child_cd.metadata.get(_PAGES)
        if pages is None:
            if child_cd.value is not None:
                raise RuntimeError(_NODE_WITHOUT_PAGES)
            return
        split_len = len(new_parent.key)
        page_size = self._page_size
        if split_len % page_size:
            raise RuntimeError(
                "SCALA unified radix split is not page-aligned: "
                f"split_len={split_len}, page_size={page_size}"
            )
        split_pages = split_len // page_size
        new_parent.component_data[ct].metadata[_PAGES] = pages[:split_pages]
        child_cd.metadata[_PAGES] = pages[split_pages:]

    def evict_component(
        self,
        node: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
        target: EvictLayer = EvictLayer.DEVICE,
    ) -> tuple[int, int]:
        cd = node.component_data[self.component_type]
        value = cd.value
        frees_device = EvictLayer.DEVICE in target and value is not None
        freed = super().evict_component(
            node,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
            target=target,
        )
        if frees_device:
            pages = cd.metadata.pop(_PAGES, None)
            if pages is None:
                raise RuntimeError(_NODE_WITHOUT_PAGES)
            self._owners[id(value)] = (value, pages)
        return freed

    def apply_component_action(self, action: ComponentAction) -> None:
        if not isinstance(action, FreeComponentDeviceSlot):
            super().apply_component_action(action)
            return
        allocator = self.cache.token_to_kv_pool_allocator
        for indices in action.indices:
            entry = self._owners.pop(id(indices), None)
            if entry is None or entry[0] is not indices:
                raise RuntimeError("SCALA free is missing host physical-page ids")
            allocator.free(indices, host_page_ids=entry[1])


class ScalaUnifiedRadixCache(UnifiedRadixCache):
    """The unified radix cache over a SCALA allocator, enabled or disabled."""

    def __init__(self, params: CacheInitParams):
        # A window component frees device rows without page ids, and its
        # constructor already reads the pools: reject before anything is built.
        if any(slot.family == TREE_WINDOW for slot in params.tree_slots or ()):
            raise RuntimeError(
                "SCALA unified radix does not support sliding-window attention"
            )
        if scala_ledger_of(params.token_to_kv_pool_allocator) is None:
            raise RuntimeError(
                "SCALA unified radix requires an allocator with a membership ledger"
            )
        params = dataclasses.replace(
            params,
            component_registry_override={
                **(params.component_registry_override or {}),
                TREE_TOKEN: ScalaFullComponent,
            },
        )
        # The override only maps a Rust selection to the Python core; any other
        # registered core may ignore the components and keep no pages on its nodes.
        backend = select_tree_core_backend(params)
        if backend != "python":
            raise RuntimeError(
                "SCALA requires a UnifiedTreeCore backend with host page metadata "
                f"support: SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND={backend!r}"
            )
        super().__init__(params)

    def insert(self, params: InsertParams) -> InsertResult:
        if not self.disable:
            if params.scala_pages is None:
                raise RuntimeError("SCALA insert is missing host page metadata")
            page_size = self.token_to_kv_pool_allocator.page_size
            # A positional list: an insert of a shorter key (the prompt
            # boundary split) carries the same list, so only a short one fails.
            if len(params.scala_pages) < len(params.key) // page_size:
                raise RuntimeError(
                    "SCALA insert page metadata does not match the aligned key: "
                    f"key_tokens={len(params.key)}, page_size={page_size}, "
                    f"pages={params.scala_pages}"
                )
        return super().insert(params)

    def free_kv_row(
        self,
        kv: ReqKvInfo,
        ranges: list[tuple[int, int]],
        *,
        rotation_base: Optional[int] = None,
    ) -> None:
        if rotation_base is not None:
            raise ValueError("SCALA does not support KV cache sharding")
        if kv.restore_done_event is not None:
            raise RuntimeError("SCALA does not support host-pool KV restore")
        free_row_ranges(
            self.token_to_kv_pool_allocator,
            kv,
            self.req_to_token_pool.req_to_token[kv.req_pool_idx],
            coalesce_ranges(ranges),
        )

    def path_scala_pages(self, node: NodeId) -> tuple[int, ...]:
        """Host pages that own the device rows cached on the path from the
        root to the node with id ``node``, in root order."""
        root = self.tree_core.root_node
        cur = self.tree_core.node_by_id(node)
        chunks: list[tuple[int, ...]] = []
        while cur is not root:
            pages = cur.component_data[BASE_COMPONENT_TYPE].metadata.get(_PAGES)
            if pages is None:
                raise RuntimeError(_NODE_WITHOUT_PAGES)
            chunks.append(pages)
            cur = cur.parent
        return tuple(page for chunk in reversed(chunks) for page in chunk)


def scala_radix_cache_factory(ctx: TreeCacheBuildContext) -> BasePrefixCache:
    return create_unified_radix_cache(ctx, cache_class=ScalaUnifiedRadixCache)


# A reload of this module must not register the name twice.
if get_radix_cache_factory(SCALA_RADIX_BACKEND) is None:
    register_radix_cache_backend(SCALA_RADIX_BACKEND, scala_radix_cache_factory)
