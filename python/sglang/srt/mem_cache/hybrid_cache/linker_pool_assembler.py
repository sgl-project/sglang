"""Materialize hybrid device pools for external cache linkers."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dcp.layout import (
    dsa_shards_index_k,
    maybe_dcp_kernel_indices,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_memory, get_parallel


def _compact_indexer_key_tag(active_indices: Sequence[int], total_buffers: int) -> str:
    """Versioned key tag isolating compact index-K layouts from dense objects."""
    if len(active_indices) == total_buffers:
        return ""
    sig = f"{total_buffers}:{','.join(map(str, active_indices))}".encode()
    digest = hashlib.sha256(sig).hexdigest()[:8]
    return f"c{len(active_indices)}_{digest}"


def _dsa_layout_key_tag(
    layer_mapping: dict[int, int | tuple[int, ...]],
) -> str:
    sig = repr(sorted(layer_mapping.items())).encode()
    return "swa-full-" + hashlib.sha256(sig).hexdigest()[:12]


class DevicePoolEntry:
    """Zero-copy linker view over one physical device pool."""

    def __init__(
        self,
        *,
        name: str,
        indices_from_pool: PoolName,
        device_pool: Any,
        components: Sequence[Sequence[torch.Tensor]],
        layer_mapping: dict[int, int | Sequence[int]],
        page_size: int,
        rows_are_pages: bool,
        packed: bool = True,
        tp_replicated: bool = False,
        dcp_sharded: bool = False,
        index_mapper: Callable[[torch.Tensor], torch.Tensor] | None = None,
        key_tag: str = "",
        draft_buffer_owners: Sequence[Any] = (),
    ):
        from sglang.srt.mem_cache.page_interleave_pool import (
            PageInterleaveKVPoolMixin,
        )

        self.name = name
        self.indices_from_pool = indices_from_pool
        self.device_pool = device_pool
        # A page-interleaved pool holds only the pages its shard rank owns.
        self.placement = None
        self.shard_rank = 0
        if isinstance(device_pool, PageInterleaveKVPoolMixin):
            self.placement = device_pool.placement
            self.shard_rank = device_pool.shard_rank
        self.components = [list(component) for component in components]
        self.layer_mapping = layer_mapping
        self.page_size = page_size
        self.packed = packed
        # MLA-family pages have no head dimension to shard, so every attention-TP
        # rank holds identical bytes; KDA state in the same group is sharded.
        self.tp_replicated = tp_replicated
        self.dcp_sharded = dcp_sharded
        self._index_mapper = index_mapper
        self.key_tag = key_tag
        self._page_offsets = torch.arange(page_size)
        self._row_span = 1 if rows_are_pages else page_size

        if not self.components or any(not component for component in self.components):
            raise ValueError(f"Device pool {name} has no storage buffers.")
        self.kv_buffer = [buffer for group in self.components for buffer in group]
        num_target_buffers = len(self.kv_buffer) - len(draft_buffer_owners)
        if num_target_buffers < 0:
            raise ValueError(f"Device pool {name} has more draft owners than buffers.")
        self.buffer_owners = [device_pool] * num_target_buffers + list(
            draft_buffer_owners
        )
        self._row_count = min(buffer.shape[0] for buffer in self.kv_buffer)

        self.buffer_meta = [
            [
                (
                    buffer.data_ptr(),
                    buffer.stride(0) * buffer.element_size(),
                    buffer.nbytes // buffer.shape[0] * self._row_span,
                )
                for buffer in component
            ]
            for component in self.components
        ]

        self._component_offsets = []
        offset = 0
        for component in self.buffer_meta:
            if not packed:
                offset = 0
            offsets = []
            for _, _, size in component:
                offsets.append(offset)
                offset += size
            self._component_offsets.append(offsets)

    @property
    def objects_per_page(self) -> int:
        # A packed entry stores a whole page as one object.
        return 1 if self.packed else len(self.components)

    def get_hybrid_pool_buffer(self) -> list[torch.Tensor]:
        return self.kv_buffer

    def translate_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self._index_mapper(indices) if self._index_mapper else indices

    def owned_pages(
        self, keys: list[str], indices: torch.Tensor, start_owner: int
    ) -> tuple[list[str], torch.Tensor]:
        """Keys and pool-local indices of the pages this shard rank owns."""
        pages = indices.reshape(-1, self.page_size)
        if len(keys) != len(pages):
            raise ValueError(
                f"Pool {self.name} got {len(keys)} keys for {len(pages)} pages."
            )
        # Owners follow the host-tracked rotation, so slicing needs no device read.
        shard_size = self.placement.spec.shard_size
        first = (self.shard_rank - start_owner) % shard_size
        owned = pages[first::shard_size].flatten()
        if envs.SGLANG_DEBUG_MEMORY_POOL.get() and len(owned):
            owners = self.placement.owner_of(owned).unique().tolist()
            assert owners == [self.shard_rank], (
                f"Pool {self.name}: start owner {start_owner} selects pages "
                f"owned by {owners}, not shard rank {self.shard_rank}"
            )
        return keys[first::shard_size], self.placement.local_index(owned)

    def _rows(self, indices: torch.Tensor) -> list[int]:
        slots = indices.detach().to(device="cpu", dtype=torch.int64).flatten()
        if slots.numel() % self.page_size:
            raise ValueError(
                f"Pool {self.name} got {slots.numel()} indices, expected a "
                f"multiple of page_size={self.page_size}."
            )
        if not slots.numel():
            return []

        pages = slots.reshape(-1, self.page_size)
        starts = pages[:, 0]
        if torch.any(starts.remainder(self.page_size)) or not torch.equal(
            pages, starts[:, None] + self._page_offsets
        ):
            raise ValueError(f"Pool {self.name} requires aligned contiguous pages.")
        rows = (
            starts.div(self.page_size, rounding_mode="floor")
            if self._row_span == 1
            else starts
        )
        first_row = int(rows.min())
        last_row = int(rows.max()) + self._row_span
        if first_row < 0 or last_row > self._row_count:
            raise ValueError(
                f"Pool {self.name} row range [{first_row}, {last_row}) exceeds "
                f"buffer shapes {[tuple(buffer.shape) for buffer in self.kv_buffer]}."
            )
        return rows.tolist()

    def get_page_buffer_meta(self, indices: torch.Tensor):
        rows = self._rows(indices)
        ptrs = [
            base_ptr + row * row_stride
            for row in rows
            for component in self.buffer_meta
            for base_ptr, row_stride, _ in component
        ]
        sizes = [
            size
            for _ in rows
            for component in self.buffer_meta
            for _, _, size in component
        ]
        return ptrs, sizes

    def prepare_locations(self, indices: torch.Tensor) -> list[int]:
        return self._rows(indices)

    def get_prepared_layer_range_meta(self, locations: Sequence[int], layer: int):
        return self.get_prepared_layers_range_meta(locations, (layer,))

    def get_prepared_layers_range_meta(
        self, locations: Sequence[int], layers: Iterable[int]
    ) -> tuple[list, list, list] | None:
        """Ranges of every mapped layer in ``layers``, one list per (location, object);
        a packed page is one object. None when no layer is mapped."""
        mapped = [self.layer_mapping.get(layer) for layer in layers]
        indices_by_layer = [
            (m,) if isinstance(m, int) else m for m in mapped if m is not None
        ]
        if not indices_by_layer:
            return None
        components = list(zip(self.buffer_meta, self._component_offsets, strict=True))
        groups = [components] if self.packed else [[c] for c in components]
        objects = [
            [
                (*component[index], offsets[index])
                for indices in indices_by_layer
                for component, offsets in group
                for index in indices
            ]
            for group in groups
        ]
        # Vectorize pointer arithmetic across (row, object, range). Sizes and
        # offsets are independent of the row and can be shared across pages.
        items = np.asarray(objects, dtype=np.int64)
        rows = np.asarray(locations, dtype=np.int64)
        ptrs = rows[:, None, None] * items[None, :, :, 1] + items[None, :, :, 0]
        return (
            ptrs.reshape(-1, items.shape[1]).tolist(),
            items[:, :, 2].tolist() * len(rows),
            items[:, :, 3].tolist() * len(rows),
        )


class DevicePoolGroup:
    """Physical device pools sharing one logical linker layer range."""

    def __init__(
        self,
        entries: Sequence[DevicePoolEntry],
        num_layers: int,
        page_size: int,
        *,
        rank_replicated: bool = False,
        restores_sidecar_drafts: bool = False,
    ):
        self.entries = list(entries)
        self.entry_map = {entry.name: entry for entry in entries}
        if len(self.entries) != len(self.entry_map):
            raise ValueError("DevicePoolGroup contains duplicate pool names.")
        self.sources = {entry.name: entry.indices_from_pool for entry in self.entries}
        self.num_layers = num_layers
        self.page_size = page_size
        self.rank_replicated = rank_replicated
        self.restores_sidecar_drafts = restores_sidecar_drafts
        self.kv_buffer = None

    def resolve_transfers(
        self,
        transfers: list[PoolTransfer],
        *,
        allow_partial: bool = False,
        allow_missing_kv: bool = False,
    ) -> list[PoolTransfer]:
        """Expand logical component transfers into physical device pools."""
        by_name = {transfer.name: transfer for transfer in transfers}
        kv = by_name.get(PoolName.KV)
        if not any(transfer.keys for transfer in transfers):
            return []
        if not allow_missing_kv and (kv is None or not kv.keys):
            return []
        if not allow_partial and not set(self.sources.values()) <= set(by_name):
            return []

        resolved = []
        for name, source_name in self.sources.items():
            source = by_name.get(source_name)
            if source is None or not source.keys:
                continue
            entry = self.entry_map[name]
            indices = source.device_indices
            keys = list(source.keys)
            if entry.placement is not None and indices is not None:
                if source.start_owner is None:
                    raise ValueError(
                        f"Pool {name} is page-interleaved but the transfer has "
                        "no start owner."
                    )
                # May leave no keys; the transfer stays so every rank takes
                # the same queue/ACK path.
                keys, indices = entry.owned_pages(keys, indices, source.start_owner)
            resolved.append(
                replace(
                    source,
                    name=name,
                    host_indices=(
                        entry.translate_indices(indices)
                        if indices is not None
                        else None
                    ),
                    keys=keys,
                    hit_policy=(
                        PoolHitPolicy.ALL_PAGES
                        if source_name == PoolName.KV
                        else source.hit_policy
                    ),
                    indices_from_pool=None,
                )
            )
        return resolved


def _with_packed_draft_mapping(
    layer_mapping: dict[int, int],
    *,
    target_device_layer_num: int,
    draft_layer_num: int,
) -> dict[int, int | tuple[int, ...]]:
    """Attach draft depth N to the same transfer layer as target layer N."""
    if draft_layer_num > len(layer_mapping):
        raise ValueError(
            "Packed draft layers exceed the target transfer layer count: "
            f"{draft_layer_num} > {len(layer_mapping)}."
        )
    result: dict[int, int | tuple[int, ...]] = dict(layer_mapping)
    for depth in range(draft_layer_num):
        result[depth] = (layer_mapping[depth], target_device_layer_num + depth)
    return result


def _build_deepseek_v4_device_pool_group(
    kvcache: Any,
    page_size: int,
    mtp_draft_device_pools: tuple[Any, ...] = (),
) -> DevicePoolGroup:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import HiSparseC4DevicePool
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _check_dsv4_indexer_page_size,
        _dsv4_low_ratio_regions,
        _dsv4_pool_infos,
        _dsv4_transfer_layer_mapping,
        _require_single_row_dsv4_swa_pages,
    )

    if isinstance(kvcache.c4_kv_pool, HiSparseC4DevicePool):
        raise ValueError("The direct external linker does not support HiSparse.")

    infos = _dsv4_pool_infos(kvcache)
    # Encoder SWA replay keeps the target window per request; the draft SWA is
    # dropped with it, a known draft accept-length cost.
    swa = infos.get(PoolName.SWA)
    entries = []
    if swa is not None:
        swa_info = swa.buffer_info
        _require_single_row_dsv4_swa_pages(
            logical_page_size=kvcache.swa_page_size,
            physical_page_size=swa_info.page_slots,
            consumer="DeepSeek-V4 direct external linker",
        )
        if kvcache.swa_page_size != page_size:
            raise ValueError(
                "DeepSeek V4 SWA page size must match the tree page size: "
                f"{kvcache.swa_page_size} != {page_size}."
            )
        draft_swa_buffers = []
        draft_swa_owners = []
        for pool in mtp_draft_device_pools:
            draft_swa = _dsv4_pool_infos(pool).get(PoolName.SWA)
            if draft_swa is None:
                raise ValueError("Packed DSV4 draft requires paged SWA storage")
            draft_swa_buffers.extend(draft_swa.buffer_info.buffers)
            draft_swa_owners.extend(
                [pool.swa_kv_pool] * len(draft_swa.buffer_info.buffers)
            )
        swa_mapping = _with_packed_draft_mapping(
            _dsv4_transfer_layer_mapping(swa.layer_ids, kvcache.start_layer),
            target_device_layer_num=len(swa_info.buffers),
            draft_layer_num=len(draft_swa_buffers),
        )
        entries.append(
            DevicePoolEntry(
                name=PoolName.SWA,
                indices_from_pool=PoolName.SWA,
                device_pool=kvcache.swa_kv_pool,
                components=[[*swa_info.buffers, *draft_swa_buffers]],
                draft_buffer_owners=draft_swa_owners,
                layer_mapping=swa_mapping,
                page_size=page_size,
                rows_are_pages=True,
            )
        )

    def add(name, source, pool, buffers, layer_mapping):
        if layer_mapping:
            entries.append(
                DevicePoolEntry(
                    name=name,
                    indices_from_pool=source,
                    device_pool=pool,
                    components=[list(buffers)],
                    layer_mapping=layer_mapping,
                    page_size=page_size,
                    rows_are_pages=True,
                )
            )

    def add_region(name, pool):
        info = infos.get(name)
        if info is not None:
            add(
                name,
                info.indices_from_pool,
                pool,
                info.buffer_info.buffers,
                _dsv4_transfer_layer_mapping(info.layer_ids, kvcache.start_layer),
            )

    add_region(PoolName.DEEPSEEK_V4_C4, kvcache.c4_kv_pool)
    if PoolName.DEEPSEEK_V4_C4_INDEXER in infos:
        _check_dsv4_indexer_page_size(
            infos[PoolName.DEEPSEEK_V4_C4_INDEXER].buffer_info, page_size
        )
    add_region(PoolName.DEEPSEEK_V4_C4_INDEXER, kvcache.c4_indexer_kv_pool)
    add_region(PoolName.DEEPSEEK_V4_C4_INDEXER_SCALE, kvcache.c4_indexer_kv_pool)
    add_region(PoolName.DEEPSEEK_V4_C128, kvcache.c128_kv_pool)
    for name, device_pool, buffers, layer_mapping in _dsv4_low_ratio_regions(
        kvcache, infos, page_size
    ):
        add(name, PoolName.KV, device_pool, buffers, layer_mapping)

    # fp8 two-pool unified_kv: one row index addresses both kv_buffer (fp8 nope) and
    # kv_buffer_rope (bf16 rope); shipping nope alone restores 512 of every 640
    # bytes and leaves stale rope. Non-fp8 layouts export no rope region.
    add_region(PoolName.DEEPSEEK_V4_C4_ROPE, kvcache.c4_kv_pool)
    add_region(PoolName.DEEPSEEK_V4_C128_ROPE, kvcache.c128_kv_pool)
    for name in (
        PoolName.DEEPSEEK_V4_C4_STATE,
        PoolName.DEEPSEEK_V4_C4_INDEXER_STATE,
    ):
        state = infos.get(name)
        if state is None:
            continue
        pool = (
            kvcache.compress_state_pools
            if name == PoolName.DEEPSEEK_V4_C4_STATE
            else kvcache.indexer_compress_state_pools
        )
        add(
            name,
            state.indices_from_pool,
            pool,
            [info.pages for info in state.buffer_info.states],
            _dsv4_transfer_layer_mapping(state.layer_ids, kvcache.start_layer),
        )
    if swa is None and any(
        entry.indices_from_pool == PoolName.SWA for entry in entries
    ):
        raise ValueError(
            "DeepSeek-V4 compress state pools take SWA page indices, which "
            "encoder SWA replay does not keep."
        )
    return DevicePoolGroup(
        entries,
        len(kvcache.stage_layer_ids),
        page_size,
        rank_replicated=True,
    )


def _build_kv_device_pool_group(
    kvcache: Any,
    page_size: int,
    mtp_draft_device_pools: tuple[Any, ...] = (),
) -> DevicePoolGroup:
    from sglang.srt.mem_cache.memory_pool import (
        DSATokenToKVPool,
        MHATokenToKVPool,
        MLATokenToKVPool,
    )

    if type(kvcache) is MHATokenToKVPool:
        return _build_mha_device_pool_group(kvcache, page_size, mtp_draft_device_pools)
    if isinstance(kvcache, DSATokenToKVPool):
        return _build_dsa_device_pool_group(kvcache, page_size, mtp_draft_device_pools)
    # MLA subclasses can add scales, layer sharding, or another row layout.
    if (
        type(kvcache) is not MLATokenToKVPool
        or get_memory().hicache_storage_key_scheme != "unified"
    ):
        raise ValueError(
            "The direct external linker supports DSA, plain MHA, and (with "
            f"unified keys) plain MLA among single KV pools, got {type(kvcache).__name__}."
        )
    if kvcache.page_size != page_size or mtp_draft_device_pools:
        raise ValueError(
            "Unified linker keys require a plain MLA pool at the tree page size "
            "without packed drafts."
        )
    if kvcache.mla_seg_page_layout:
        raise ValueError(
            "Unified linker keys require token-major MLA pages. "
            "Disable seg-packed MLA to use the direct linker."
        )
    entry = DevicePoolEntry(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=kvcache,
        components=[kvcache.kv_buffer],
        layer_mapping={i: i for i in range(kvcache.layer_num)},
        page_size=page_size,
        rows_are_pages=False,
    )
    return DevicePoolGroup([entry], kvcache.layer_num, page_size, rank_replicated=True)


def _build_mha_device_pool_group(
    kvcache: Any,
    page_size: int,
    mtp_draft_device_pools: tuple[Any, ...] = (),
) -> DevicePoolGroup:
    if (
        kvcache.page_size != page_size
        or get_parallel().attn_dcp_size > 1
        or mtp_draft_device_pools
    ):
        raise ValueError(
            "The direct external linker supports a plain MHA pool only at the "
            "tree page size, without DCP or packed draft KV."
        )
    if kvcache.use_hnd or kvcache.kv_cache_layout != "nhd":
        raise ValueError(
            "The direct external linker supports a plain MHA pool only with "
            f"NHD layout, got {kvcache.kv_cache_layout!r} (use_hnd={kvcache.use_hnd})."
        )
    layer_mapping = {layer: layer for layer in range(len(kvcache.k_buffer))}
    entry = _mha_device_pool_entry(PoolName.KV, kvcache, layer_mapping, page_size)
    # Not rank_replicated: MHA heads are TP-sharded.
    return DevicePoolGroup([entry], len(layer_mapping), page_size)


def _build_dsa_device_pool_group(
    kvcache: Any,
    page_size: int,
    mtp_draft_device_pools: tuple[Any, ...] = (),
    *,
    layer_mapping: dict[int, int] | None = None,
) -> DevicePoolGroup:
    if kvcache.page_size != page_size:
        raise ValueError(
            "DSA KV page size must match the tree page size: "
            f"{kvcache.page_size} != {page_size}."
        )
    num_layers = kvcache.layer_num
    if any(pool.page_size != page_size for pool in mtp_draft_device_pools):
        raise ValueError("DSA MTP page size must match the tree page size.")
    draft_kv_buffers = [
        buffer for pool in mtp_draft_device_pools for buffer in pool.kv_buffer
    ]
    draft_indexer_buffers = [
        buffer
        for pool in mtp_draft_device_pools
        for buffer in pool.index_k_with_scale_buffer
    ]
    if len(draft_kv_buffers) != len(draft_indexer_buffers):
        raise ValueError("DSA MTP KV and indexer draft layer counts must match.")
    has_subset_layout = layer_mapping is not None
    layer_mapping = _with_packed_draft_mapping(
        (
            layer_mapping
            if layer_mapping is not None
            else {layer: layer for layer in range(num_layers)}
        ),
        target_device_layer_num=num_layers,
        draft_layer_num=len(draft_kv_buffers),
    )
    layout_tag = _dsa_layout_key_tag(layer_mapping) if has_subset_layout else ""
    if any(
        not kvcache.index_k_with_scale_buffer[depth].numel()
        for depth in range(len(draft_indexer_buffers))
    ):
        raise ValueError(
            "DSA MTP index-K packs onto target layers 0..n-1, which must store index-K."
        )
    entries = [
        DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=kvcache,
            components=[[*kvcache.kv_buffer, *draft_kv_buffers]],
            draft_buffer_owners=[
                pool for pool in mtp_draft_device_pools for _ in pool.kv_buffer
            ],
            layer_mapping=layer_mapping,
            page_size=page_size,
            rows_are_pages=False,
            key_tag=layout_tag,
        ),
    ]
    # Shared-topk slots have zero-row placeholders. Only owning layers have
    # index keys to transfer; draft index keys travel with draft latent KV.
    index_buffers = [*kvcache.index_k_with_scale_buffer, *draft_indexer_buffers]
    active = {
        index: packed
        for packed, index in enumerate(
            index for index, buffer in enumerate(index_buffers) if buffer.numel()
        )
    }
    index_mapping = {}
    for layer, indices in layer_mapping.items():
        indices = (indices,) if isinstance(indices, int) else indices
        mapped = tuple(active[index] for index in indices if index in active)
        if mapped:
            index_mapping[layer] = mapped[0] if len(mapped) == 1 else mapped
    if active:
        compact_tag = _compact_indexer_key_tag(tuple(active), len(index_buffers))
        indexer_tag = "_".join(filter(None, (layout_tag, compact_tag)))
        entries.append(
            DevicePoolEntry(
                name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                device_pool=kvcache,
                components=[[index_buffers[index] for index in active]],
                draft_buffer_owners=[
                    pool
                    for pool in mtp_draft_device_pools
                    for buffer in pool.index_k_with_scale_buffer
                    if buffer.numel()
                ],
                layer_mapping=index_mapping,
                page_size=page_size,
                rows_are_pages=True,
                key_tag=indexer_tag,
            )
        )
    return DevicePoolGroup(
        entries, max(layer_mapping) + 1, page_size, rank_replicated=True
    )


def _build_dsa_swa_device_pool_group(
    kvcache: Any, params: Any, page_size: int
) -> DevicePoolGroup:
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _swa_layer_mappings,
    )
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MLATokenToKVPool

    if get_parallel().attn_dcp_size != 1:
        raise ValueError("The FULL/SWA direct linker does not support DCP yet.")
    full, swa = kvcache.full_kv_pool, kvcache.swa_kv_pool
    drafts = getattr(params, "mtp_draft_device_pools", ())
    if type(swa) is not MLATokenToKVPool or any(
        type(pool) is not DSATokenToKVPool for pool in drafts
    ):
        raise ValueError(
            "The FULL/SWA linker requires DSA FULL, MLA SWA, and DSA MTP pools."
        )
    if swa.page_size != page_size:
        raise ValueError("SWA KV page size must match the tree page size.")
    full_mapping, swa_mapping = _swa_layer_mappings(kvcache)
    entries = _build_dsa_device_pool_group(
        full, page_size, drafts, layer_mapping=full_mapping
    ).entries
    for entry in entries:
        entry.tp_replicated = True
    entries.append(
        DevicePoolEntry(
            name=PoolName.SWA,
            indices_from_pool=PoolName.SWA,
            device_pool=swa,
            components=[swa.kv_buffer],
            layer_mapping=swa_mapping,
            page_size=page_size,
            rows_are_pages=False,
            tp_replicated=True,
        )
    )
    return DevicePoolGroup(
        entries,
        max(full_mapping.keys() | swa_mapping.keys()) + 1,
        page_size,
        rank_replicated=True,
    )


def _with_draft_buffers(
    layer_mapping: dict[int, int | tuple[int, ...]],
    draft_buffer_indices: Sequence[int],
) -> dict[int, int | tuple[int, ...]]:
    """Attach packed draft buffers to the pool's last transfer layer; drafts
    run after the whole target forward, so the last layer bounds their wait."""
    if not draft_buffer_indices:
        return layer_mapping
    last = max(layer_mapping)
    mapped = layer_mapping[last]
    return layer_mapping | {
        last: (
            *((mapped,) if isinstance(mapped, int) else mapped),
            *draft_buffer_indices,
        )
    }


def _mha_device_pool_entry(
    name: PoolName,
    pool: Any,
    layer_mapping: dict[int, int],
    page_size: int,
    indices_from_pool: PoolName | None = None,
    draft_pools: Sequence[Any] = (),
) -> DevicePoolEntry:
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8

    parts = [pool.k_buffer, pool.v_buffer]
    if isinstance(pool, MHATokenToKVPoolMXFP8):
        # Only whole aligned pages move, and a page's scales are contiguous in
        # both layouts, so they ride as rows aligned with the payload slots.
        slots = pool.k_buffer[0].shape[0]
        parts += [
            [scale.view(torch.uint8).reshape(slots, -1) for scale in scales]
            for scales in (pool.k_scale_buffer, pool.v_scale_buffer)
        ]
    elif pool.k_scale_buffer is not None or pool.native_k_scale_buffer is not None:
        raise ValueError(
            "The direct external linker does not support FP4 scaled KV caches yet."
        )
    if any(p.page_size != page_size for p in draft_pools):
        raise ValueError("Draft KV page size must match the tree page size.")
    num_layers = len(pool.k_buffer)
    if any(
        p.k_scale_buffer is not None or p.native_k_scale_buffer is not None
        for p in draft_pools
    ):
        raise ValueError(
            "The direct external linker does not support scaled draft KV caches yet."
        )
    buffers = [buffer for part in parts for buffer in part]
    draft_buffer_indices = []
    draft_buffer_owners = []
    for draft in draft_pools:
        for k, v in zip(draft.k_buffer, draft.v_buffer, strict=True):
            draft_buffer_indices += [len(buffers), len(buffers) + 1]
            buffers += [k, v]
            draft_buffer_owners += [draft, draft]
    return DevicePoolEntry(
        name=name,
        indices_from_pool=indices_from_pool or name,
        device_pool=pool,
        components=[buffers],
        draft_buffer_owners=draft_buffer_owners,
        layer_mapping=_with_draft_buffers(
            {
                layer: tuple(part * num_layers + index for part in range(len(parts)))
                for layer, index in layer_mapping.items()
            },
            draft_buffer_indices,
        ),
        page_size=page_size,
        rows_are_pages=False,
    )


def _split_sidecar_draft_pools(
    draft_pools: Sequence[Any],
) -> tuple[list[Any], list[Any]] | None:
    """Split hybrid-SWA sidecar drafts into the sub-pools that follow target KV
    indices and those that follow target SWA indices; None if any is unsupported."""
    from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    kv_drafts, swa_drafts = [], []
    for draft in draft_pools:
        if type(draft) is MHATokenToKVPool:
            # A DFlash draft on the target's SWA ids is sized to the SWA pool.
            (swa_drafts if draft.follows_target_swa_ids else kv_drafts).append(draft)
            continue
        if not isinstance(draft, BaseSWAKVPool) or not all(
            type(sub) is MHATokenToKVPool
            for sub in (draft.full_kv_pool, draft.swa_kv_pool)
        ):
            return None
        if draft.full_kv_pool.layer_num:
            kv_drafts.append(draft.full_kv_pool)
        if draft.swa_kv_pool.layer_num:
            # A draft SWA pool addressed by full-token ids rides the KV pages;
            # a linker page may mix head geometries.
            if draft.swa_uses_full_indices:
                kv_drafts.append(draft.swa_kv_pool)
            else:
                swa_drafts.append(draft.swa_kv_pool)
    return kv_drafts, swa_drafts


def _mamba_device_pool_entry(
    state: Any,
    start_layer: int,
    draft_mamba_pools: Sequence[Any] = (),
) -> DevicePoolEntry:
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _stage_local_layer_mapping,
    )

    # TODO(alphabetc1): support unified memory for hybrid Mamba models.
    if get_memory().enable_unified_memory:
        raise ValueError(
            "The direct external linker does not support --enable-unified-memory "
            "on hybrid Mamba models yet."
        )
    # TODO(alphabetc1): support int8 Mamba checkpoints and Mamba side states.
    if (
        state.ckpt_pool is not None
        or state.short_conv_pool.enabled
        or state.ngram_pool.enabled
    ):
        raise ValueError(
            "The direct external linker does not support int8 Mamba checkpoints "
            "or Mamba side states yet."
        )

    mamba_pool = state.pool
    # Separate draft state shares the target's slot indices.
    pools = (mamba_pool, *draft_mamba_pools)
    buffers = [(pool.mamba_cache.temporal, *pool.mamba_cache.conv) for pool in pools]
    # One row per state slot; conv-only models carry an empty temporal state.
    components = [
        [
            pool_buffers[i][layer]
            for pool, pool_buffers in zip(pools, buffers)
            for layer in range(pool.num_mamba_layers)
        ]
        for i, buffer in enumerate(buffers[0])
        if buffer.numel() > 0
    ]
    num_target_layers = mamba_pool.num_mamba_layers
    num_draft_layers = sum(pool.num_mamba_layers for pool in draft_mamba_pools)
    return DevicePoolEntry(
        name=PoolName.MAMBA,
        indices_from_pool=PoolName.MAMBA,
        device_pool=mamba_pool,
        components=components,
        layer_mapping=_with_draft_buffers(
            _stage_local_layer_mapping(state.layer_map, start_layer),
            range(num_target_layers, num_target_layers + num_draft_layers),
        ),
        page_size=1,
        rows_are_pages=True,
    )


def _build_mamba_swa_device_pool_group(
    kvcache: Any, params: Any, page_size: int
) -> DevicePoolGroup:
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _swa_layer_mappings,
    )

    full_mapping, swa_mapping = _swa_layer_mappings(kvcache)
    drafts = params.mtp_draft_device_pools
    # A draft SWA pool addressed by full-token ids rides the KV pages; unlike
    # a host pool, a linker page may mix head geometries.
    kv_drafts = [
        pool
        for draft in drafts
        for pool, uses_kv_indices in (
            (draft.full_kv_pool, True),
            (draft.swa_kv_pool, draft.swa_uses_full_indices),
        )
        if pool.layer_num and uses_kv_indices
    ]
    swa_drafts = [
        draft.swa_kv_pool
        for draft in drafts
        if draft.swa_kv_pool.layer_num and not draft.swa_uses_full_indices
    ]
    # Non-packed sidecar drafts ride the same entries as packed MTP drafts.
    split = _split_sidecar_draft_pools(params.sidecar_draft_device_pools)
    if split is not None:
        kv_drafts += split[0]
        swa_drafts += split[1]
    entries = [
        _mha_device_pool_entry(
            PoolName.KV,
            kvcache.full_kv_pool,
            full_mapping,
            page_size,
            draft_pools=kv_drafts,
        ),
        _mha_device_pool_entry(
            PoolName.SWA,
            kvcache.swa_kv_pool,
            swa_mapping,
            page_size,
            draft_pools=swa_drafts,
        ),
        _mamba_device_pool_entry(
            params.token_to_kv_pool_allocator.state,
            kvcache.start_layer,
            params.mtp_draft_mamba_pools,
        ),
    ]
    num_layers = max(layer for entry in entries for layer in entry.layer_mapping)
    return DevicePoolGroup(
        entries, num_layers + 1, page_size, restores_sidecar_drafts=split is not None
    )


def _build_swa_device_pool_group(
    kvcache: Any, params: Any, page_size: int
) -> DevicePoolGroup:
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _swa_layer_mappings,
    )
    from sglang.srt.mem_cache.memory_pool import (
        DSATokenToKVPool,
        MHATokenToKVPool,
        MHATokenToKVPoolMXFP8,
    )
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    if type(kvcache.full_kv_pool) is DSATokenToKVPool:
        return _build_dsa_swa_device_pool_group(kvcache, params, page_size)

    pools = (kvcache.full_kv_pool, kvcache.swa_kv_pool)
    split = _split_sidecar_draft_pools(params.sidecar_draft_device_pools)
    kv_drafts, swa_drafts = split or ((), ())
    if (
        type(kvcache) is not SWAKVPool
        or any(
            type(pool) not in (MHATokenToKVPool, MHATokenToKVPoolMXFP8)
            for pool in pools
        )
        or any(
            pool.kv_cache_layout != "nhd" for pool in (*pools, *kv_drafts, *swa_drafts)
        )
        or params.mtp_draft_device_pools
    ):
        raise ValueError(
            "The direct external linker supports FULL + SWA models only with "
            "slot-major (NHD) MHA pools, without packed draft KV."
        )
    if any(pool.page_size != page_size for pool in pools):
        raise ValueError(
            "FULL + SWA KV page size must match the tree page size: "
            f"{[pool.page_size for pool in pools]} != {page_size}."
        )

    full_mapping, swa_mapping = _swa_layer_mappings(kvcache)
    entries = [
        _mha_device_pool_entry(
            PoolName.KV,
            kvcache.full_kv_pool,
            full_mapping,
            page_size,
            draft_pools=kv_drafts,
        ),
        _mha_device_pool_entry(
            PoolName.SWA,
            kvcache.swa_kv_pool,
            swa_mapping,
            page_size,
            draft_pools=swa_drafts,
        ),
    ]
    num_layers = max(layer for entry in entries for layer in entry.layer_mapping)
    return DevicePoolGroup(
        entries, num_layers + 1, page_size, restores_sidecar_drafts=split is not None
    )


def _build_mamba_device_pool_group(
    kvcache: Any, params: Any, page_size: int
) -> DevicePoolGroup:
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _stage_local_layer_mapping,
    )
    from sglang.srt.mem_cache.memory_pool import (
        DSATokenToKVPool,
        HybridLinearKVPool,
        MLATokenToKVPool,
    )
    from sglang.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

    full_kv_pool = kvcache.full_kv_pool
    if type(kvcache) not in (HybridLinearKVPool, SparseMqaTokenToKVPool) or type(
        full_kv_pool
    ) not in (
        MLATokenToKVPool,
        DSATokenToKVPool,
    ):
        raise ValueError(
            "The direct external linker supports FULL + MAMBA models only with a "
            "plain MLA or DSA pool."
        )
    draft_pools = [
        draft.layer_router.wrapped_view() or draft
        for draft in params.mtp_draft_device_pools
    ]
    if any(
        type(draft) not in (MLATokenToKVPool, DSATokenToKVPool)
        or draft.page_size != full_kv_pool.page_size
        or (
            type(draft) is DSATokenToKVPool
            and type(full_kv_pool) is not DSATokenToKVPool
        )
        for draft in draft_pools
    ):
        raise ValueError(
            "Packed draft KV must follow the target's MLA/DSA page layout."
        )
    parallel = get_parallel()
    dcp_size = parallel.attn_dcp_size
    dcp_sharded = dcp_size > 1
    # A tree page counts widened ids; this rank keeps 1/dcp_size of it as one
    # physical page of page_size // dcp_size rows.
    dcp_mapper = (
        partial(
            maybe_dcp_kernel_indices, dcp_size=dcp_size, dcp_rank=parallel.attn_dcp_rank
        )
        if dcp_sharded
        else None
    )

    full_mapping = _stage_local_layer_mapping(
        kvcache.full_attention_layer_id_mapping, kvcache.start_layer
    )
    full_buffers = full_kv_pool.kv_buffer
    draft_buffers = [buffer for draft in draft_pools for buffer in draft.kv_buffer]
    entries = [
        DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=full_kv_pool,
            components=[[*full_buffers, *draft_buffers]],
            draft_buffer_owners=[
                draft for draft in draft_pools for _ in draft.kv_buffer
            ],
            layer_mapping=_with_draft_buffers(
                full_mapping,
                range(len(full_buffers), len(full_buffers) + len(draft_buffers)),
            ),
            page_size=page_size // dcp_size,
            rows_are_pages=False,
            tp_replicated=True,
            dcp_sharded=dcp_sharded,
            index_mapper=dcp_mapper,
        ),
        _mamba_device_pool_entry(
            params.token_to_kv_pool_allocator.state,
            kvcache.start_layer,
            params.mtp_draft_mamba_pools,
        ),
    ]
    if type(full_kv_pool) is DSATokenToKVPool:
        # One indexer row per KV page; shared-topk layers keep zero-row
        # placeholders, so only the owning layers are transferred.
        buffers = full_kv_pool.index_k_with_scale_buffer
        active = {
            layer: i
            for i, layer in enumerate(
                layer for layer, buffer in enumerate(buffers) if buffer.numel()
            )
        }
        draft_indexers = [
            (draft, buffer)
            for draft in draft_pools
            if type(draft) is DSATokenToKVPool
            for buffer in draft.index_k_with_scale_buffer
            if buffer.numel()
        ]
        if active or draft_indexers:
            if dcp_sharded and not dsa_shards_index_k():
                raise ValueError(
                    "The direct external linker requires sharded DSA index-K "
                    "when attention DCP is enabled."
                )
            indexer_mapping = {
                layer: active[index]
                for layer, index in full_mapping.items()
                if index in active
            }
            draft_rows = range(len(active), len(active) + len(draft_indexers))
            if indexer_mapping:
                indexer_mapping = _with_draft_buffers(indexer_mapping, draft_rows)
            else:
                indexer_mapping = {max(full_mapping): tuple(draft_rows)}
            entries.append(
                DevicePoolEntry(
                    name=PoolName.INDEXER,
                    indices_from_pool=PoolName.KV,
                    device_pool=full_kv_pool,
                    components=[
                        [buffers[layer] for layer in active]
                        + [buffer for _, buffer in draft_indexers]
                    ],
                    draft_buffer_owners=[draft for draft, _ in draft_indexers],
                    layer_mapping=indexer_mapping,
                    page_size=page_size // dcp_size,
                    rows_are_pages=True,
                    tp_replicated=True,
                    dcp_sharded=dcp_sharded,
                    index_mapper=dcp_mapper,
                    key_tag=_compact_indexer_key_tag(
                        tuple(active)
                        + tuple(
                            range(
                                len(buffers),
                                len(buffers) + len(draft_indexers),
                            )
                        ),
                        len(buffers) + len(draft_indexers),
                    ),
                )
            )
    num_layers = 1 + max(layer for entry in entries for layer in entry.layer_mapping)
    num_layers = max(
        [num_layers, *(pool.layer_num for pool in params.sidecar_draft_device_pools)]
    )
    entries.extend(
        _sidecar_draft_entries(
            params, page_size, num_layers, dcp_size=dcp_size, dcp_mapper=dcp_mapper
        )
    )
    # Not rank_replicated: the Mamba state is TP-sharded.
    return DevicePoolGroup(entries, num_layers, page_size, restores_sidecar_drafts=True)


def _sidecar_draft_entries(
    params: Any,
    page_size: int,
    num_layers: int,
    *,
    dcp_size: int = 1,
    dcp_mapper: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> list[DevicePoolEntry]:
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    entries = []
    for draft_pool in params.sidecar_draft_device_pools:
        draft_dcp_sharded = dcp_size > 1 and draft_pool.rows_are_dcp_collapsed
        draft_page_size = page_size // dcp_size if draft_dcp_sharded else page_size
        if draft_pool.page_size != draft_page_size:
            raise ValueError("Draft KV page size must match the tree page size.")
        if draft_pool.layer_num > num_layers:
            raise ValueError("Draft KV has more layers than the target transfers.")
        # Draft depth i waits on the tail transfer layer carrying its KV.
        offset = num_layers - draft_pool.layer_num
        layer_mapping = {offset + layer: layer for layer in range(draft_pool.layer_num)}
        if type(draft_pool) is MLATokenToKVPool:
            entry = DevicePoolEntry(
                name=PoolName.DRAFT,
                indices_from_pool=PoolName.KV,
                device_pool=draft_pool,
                components=[draft_pool.kv_buffer],
                layer_mapping=layer_mapping,
                page_size=draft_page_size,
                rows_are_pages=False,
                tp_replicated=True,
                dcp_sharded=draft_dcp_sharded,
                index_mapper=dcp_mapper if draft_dcp_sharded else None,
            )
        else:
            entry = _mha_device_pool_entry(
                PoolName.DRAFT,
                draft_pool,
                layer_mapping,
                page_size,
                indices_from_pool=PoolName.KV,
            )
        entries.append(entry)
    return entries


def _build_minimax_m3_nvfp4_device_pool_group(
    kvcache: Any, params: Any, page_size: int
) -> DevicePoolGroup:
    from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
        MiniMaxM3Nvfp4IndexKPool,
        MiniMaxM3Nvfp4KVPool,
        MiniMaxM3Nvfp4MainKVPool,
    )

    # TODO(alphabetc1): support the bf16 MiniMax sparse pools and HiSparse.
    main_pool, index_pool = kvcache.main_pool, kvcache.index_k_pool
    if not (
        isinstance(kvcache, MiniMaxM3Nvfp4KVPool)
        and type(main_pool) is MiniMaxM3Nvfp4MainKVPool
        and type(index_pool) is MiniMaxM3Nvfp4IndexKPool
        and not params.mtp_draft_device_pools
    ):
        raise ValueError(
            "The direct external linker supports MiniMax sparse models only with "
            "the M3.1 NVFP4 pools, without HiSparse or packed draft KV."
        )
    if main_pool.page_size != page_size:
        raise ValueError(
            "MiniMax NVFP4 page size must match the tree page size: "
            f"{main_pool.page_size} != {page_size}."
        )

    entries = [
        DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=main_pool,
            components=[main_pool.rows],
            layer_mapping={layer: layer for layer in range(main_pool.layer_num)},
            page_size=page_size,
            rows_are_pages=True,
        ),
        DevicePoolEntry(
            name=PoolName.INDEXER,
            indices_from_pool=PoolName.KV,
            device_pool=index_pool,
            components=[index_pool.rows],
            layer_mapping={
                layer_id - kvcache.start_layer: index
                for layer_id, index in kvcache.index_k_layer_id_mapping.items()
            },
            page_size=page_size,
            rows_are_pages=True,
        ),
        *_sidecar_draft_entries(params, page_size, main_pool.layer_num),
    ]
    # Not rank_replicated: the KV heads are TP-sharded.
    return DevicePoolGroup(
        entries, main_pool.layer_num, page_size, restores_sidecar_drafts=True
    )


def resolve_hybrid_device_pool_group(
    *,
    kvcache: Any,
    page_size: int,
    params: Any,
    components: set[ComponentType],
) -> DevicePoolGroup:
    """Materialize a direct-linker pool group through the hybrid registry."""
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _select_strategy,
    )

    group = _select_strategy(kvcache, components).build_direct_linker_pool_group(
        kvcache=kvcache,
        params=params,
        page_size=page_size,
    )
    if (
        getattr(params, "sidecar_draft_device_pools", ())
        and PoolName.DRAFT not in group.entry_map
        and not group.restores_sidecar_drafts
    ):
        raise ValueError(
            "The direct external linker does not support this model's draft KV."
        )
    return group
