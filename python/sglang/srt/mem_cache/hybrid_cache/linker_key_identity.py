# SPDX-License-Identifier: Apache-2.0
"""Build L3 object identities for direct-linker device pools."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.srt.mem_cache.hicache_key_scheme import normalize_dtype, plan_unified_kv
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.kv.memory.views import MHAKVView, MLAKVView
from sglang.srt.runtime_context import (
    get_memory,
    get_model,
    get_parallel,
    get_serving,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolGroup


class LinkerStorageLayout(msgspec.Struct, frozen=True):
    model_name: str
    # Unified key suffixes per pool; None selects the rank-suffix keys.
    suffixes: dict[PoolName, list[str]] | None
    entries: dict[PoolName, DevicePoolEntry]


def _canonical_entry(
    entry: DevicePoolEntry, num_layers: int
) -> tuple[DevicePoolEntry, int] | None:
    """Return the exact page-unified byte order for a dense primary KV pool."""
    pool, layers = entry.device_pool, range(num_layers)
    # Packed drafts, scale buffers, and hybrid layer maps change the mapping.
    if isinstance(pool, MLAKVView):
        row, mapping = (1, pool.kv_cache_dim), {i: i for i in layers}
    elif isinstance(pool, MHAKVView) and pool.head_dim == pool.v_head_dim:
        row = (pool.head_num, pool.head_dim)
        mapping = {i: (i, num_layers + i) for i in layers}
    else:
        return None
    if entry.layer_mapping != mapping or any(
        buffer.shape[1:] != row
        or buffer.dtype != pool.store_dtype
        or not buffer.is_contiguous()
        for buffer in entry.kv_buffer
    ):
        return None
    if isinstance(pool, MLAKVView):
        return entry, 0
    pairs = zip(pool.k_buffer, pool.v_buffer, strict=True)
    return (
        DevicePoolEntry(
            name=entry.name,
            indices_from_pool=entry.indices_from_pool,
            device_pool=pool,
            components=[[buffer for pair in pairs for buffer in pair]],
            layer_mapping={i: (2 * i, 2 * i + 1) for i in layers},
            page_size=entry.page_size,
            rows_are_pages=False,
            tp_replicated=entry.tp_replicated,
        ),
        pool.head_num,
    )


def _head_group_entry(entry: DevicePoolEntry, head_group_num: int) -> DevicePoolEntry:
    """Expose each token's contiguous head slice as a page-strided buffer."""
    page_size = entry.page_size
    buffers = entry.components[0]
    num_heads = buffers[0].size(1)
    heads_per_group = num_heads // head_group_num
    # Each object is ordered by layer, K/V, then token. Selecting a token's
    # position within every page keeps these views affine in the page index.
    components = [
        [
            buffer[token::page_size, head : head + heads_per_group, :]
            for buffer in buffers
            for token in range(page_size)
        ]
        for head in range(0, num_heads, heads_per_group)
    ]
    ranges_per_layer = 2 * page_size
    return DevicePoolEntry(
        name=entry.name,
        indices_from_pool=entry.indices_from_pool,
        device_pool=entry.device_pool,
        components=components,
        layer_mapping={
            layer: tuple(
                range(layer * ranges_per_layer, (layer + 1) * ranges_per_layer)
            )
            for layer in entry.layer_mapping
        },
        page_size=page_size,
        rows_are_pages=True,
        packed=False,
        tp_replicated=entry.tp_replicated,
    )


def build_linker_storage_layout(
    kvcache, pool_group: DevicePoolGroup, *, params: CacheInitParams
) -> LinkerStorageLayout:
    """Match HiCache's page-unified keys and bytes for a dense MHA or MLA pool."""
    memory = get_memory()
    if memory.kv_storage_key_scheme != "unified":
        return LinkerStorageLayout(get_model().model_path, None, pool_group.entry_map)
    # Side pools (indexers, windows, Mamba state, drafts) have no page-unified
    # byte order yet, so reject them instead of keying them ad hoc.
    side_pools = sorted(
        str(name) for name in pool_group.entry_map if name != PoolName.KV
    )
    if side_pools:
        raise ValueError(
            "--kv-storage-key-scheme unified with the direct linker supports only a "
            f"dense MHA or MLA KV pool; this model also has: {', '.join(side_pools)}."
        )
    primary = pool_group.entry_map.get(PoolName.KV)
    canonical = (
        _canonical_entry(primary, pool_group.num_layers)
        if primary is not None
        else None
    )
    if canonical is None:
        raise ValueError(
            "--kv-storage-key-scheme unified with the direct linker requires a dense "
            "MHA or MLA KV pool without packed drafts or scale buffers."
        )
    entry, local_heads = canonical
    parallel = get_parallel()
    dtype = normalize_dtype(entry.device_pool.dtype)
    # Same model id as cache_controller.storage_model_name for an untagged pool.
    model_name = "-".join(
        filter(None, (get_serving().served_model_name, f"dtype_{dtype}"))
    )
    plan = plan_unified_kv(
        model_id=model_name,
        dtype=dtype,
        page_size=entry.page_size,
        rank_replicated=local_heads == 0,
        local_kv_heads=local_heads,
        head_group=memory.kv_storage_head_partition,
        attn_tp_rank=parallel.attn_tp_rank,
        attn_tp_size=parallel.attn_tp_size,
        attn_cp_size=params.attn_cp_size,
        start_layer=kvcache.start_layer,
        end_layer=kvcache.start_layer + pool_group.num_layers,
        is_final_stage=params.pp_rank == params.pp_size - 1,
    )
    # HiCache's page_unified kernels move a token's head-group row in 16-byte units.
    if entry.kv_buffer[0][0].nbytes // plan.head_group_num % 16:
        raise ValueError("Page-unified head-group rows must be 16-byte multiples.")
    if plan.head_group_num > 1:
        entry = _head_group_entry(entry, plan.head_group_num)
    return LinkerStorageLayout(
        model_name, {PoolName.KV: plan.suffixes}, {PoolName.KV: entry}
    )
