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
"""Read-only, frozen projection of legacy and unified KV/indexer/state pools.

Projects both legacy static pools (`MHATokenToKVPool`, `MLATokenToKVPool`,
`SWAKVPool`, `HybridLinearKVPool`, `MambaPool`) and unified pools
(`RoutedKVCache`, `StateView`, `IndexKeyView`, fused draft views) through
`KVLayerRouter` and the public `KVLayoutView` hierarchy.

Tensor views are exposed verbatim (without reshaping, copying, or waiting on
layer-wise transfers) so callers observe shape, stride, and storage dtype
directly on each tensor.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import INDEX_K_PART, STATE_PART
from sglang.srt.mem_cache.kv.memory.views import MHAKVView, MLAKVView

_EMPTY_TENSOR_MAP: Mapping[str, torch.Tensor] = MappingProxyType({})
_REPLAYSSM_FIELDS: Tuple[str, ...] = (
    "replayssm_d",
    "replayssm_k",
    "replayssm_g",
    "replayssm_rawv",
    "replayssm_rawk",
    "replayssm_beta",
    "replayssm_cursor",
)


class KVSubPoolView(msgspec.Struct, frozen=True, kw_only=True):
    """Frozen view of one token-KV sub-pool (full attention or sliding window)."""

    name: str
    kind: Literal["mha", "mla"]
    window: Optional[int] = None
    page_size: int
    dtype: torch.dtype
    store_dtype: torch.dtype
    reserved_capacity: int
    serving_capacity: int
    # Model layer_id -> 0-based local layer index inside this sub-pool.
    layer_mapping: Mapping[int, int]
    # MHA populates k_buffers and v_buffers; MLA populates kv_buffers.
    k_buffers: Optional[Mapping[int, torch.Tensor]] = None
    v_buffers: Optional[Mapping[int, torch.Tensor]] = None
    kv_buffers: Optional[Mapping[int, torch.Tensor]] = None
    kv_cache_dim: Optional[int] = None


class IndexKeyPoolView(msgspec.Struct, frozen=True, kw_only=True):
    """Frozen view of a DSA sparse-attention indexer-key cache."""

    page_size: int
    layer_mapping: Mapping[int, int]
    buffers: Mapping[int, torch.Tensor]


class StateLayerView(msgspec.Struct, frozen=True, kw_only=True):
    """Frozen view of one recurrent (Mamba / GDN / KDA) layer's state buffers."""

    conv: Tuple[torch.Tensor, ...]
    temporal: torch.Tensor
    intermediate_conv_window: Tuple[torch.Tensor, ...] = ()
    intermediate_ssm: Optional[torch.Tensor] = None
    replayssm_buffers: Mapping[str, torch.Tensor] = _EMPTY_TENSOR_MAP


class StatePoolView(msgspec.Struct, frozen=True, kw_only=True):
    """Frozen view of a runner's recurrent state pool."""

    capacity: int
    reserved_capacity: int
    layer_mapping: Mapping[int, int]
    layers: Mapping[int, StateLayerView]


class PoolView(msgspec.Struct, frozen=True, kw_only=True):
    """Frozen snapshot of a runner's KV, indexer, state, and request-table storage."""

    # True on unified pools whose slot ids are virtual and translated via RunnerIds.
    requires_physical_ids: bool = False
    post_capture_active: bool = False
    req_to_token: Optional[torch.Tensor] = None
    sub_pools: Tuple[KVSubPoolView, ...] = ()
    indexer: Optional[IndexKeyPoolView] = None
    state: Optional[StatePoolView] = None

    def sub_pool(self, name: str) -> Optional[KVSubPoolView]:
        for sp in self.sub_pools:
            if sp.name == name:
                return sp
        return None

    def full_kv(self) -> Optional[KVSubPoolView]:
        """The full-attention KV sub-pool, or None when the pool holds none."""
        if (by_name := self.sub_pool("full")) is not None:
            return by_name
        non_window = [sp for sp in self.sub_pools if sp.window is None]
        return non_window[0] if len(non_window) == 1 else None

    def all_tensors(self) -> Tuple[torch.Tensor, ...]:
        """Every backing tensor in deterministic order (for identity checks)."""
        tensors: list[torch.Tensor] = []
        for sp in self.sub_pools:
            if sp.kv_buffers is not None:
                tensors.extend(sp.kv_buffers[l] for l in sorted(sp.kv_buffers))
            elif sp.k_buffers is not None and sp.v_buffers is not None:
                tensors.extend(sp.k_buffers[l] for l in sorted(sp.k_buffers))
                tensors.extend(sp.v_buffers[l] for l in sorted(sp.v_buffers))
        if self.indexer is not None:
            tensors.extend(
                self.indexer.buffers[l] for l in sorted(self.indexer.buffers)
            )
        if self.state is not None:
            for l in sorted(self.state.layers):
                s = self.state.layers[l]
                tensors.extend((*s.conv, s.temporal, *s.intermediate_conv_window))
                if s.intermediate_ssm is not None:
                    tensors.append(s.intermediate_ssm)
                tensors.extend(
                    s.replayssm_buffers[k] for k in sorted(s.replayssm_buffers)
                )
        if self.req_to_token is not None:
            tensors.append(self.req_to_token)
        return tuple(tensors)


def _infer_kind(view: Any) -> Optional[Literal["mha", "mla"]]:
    if isinstance(view, MLAKVView) or getattr(view, "kv_buffer", None) is not None:
        return "mla"
    if isinstance(view, MHAKVView) or (
        getattr(view, "k_buffer", None) is not None
        and getattr(view, "v_buffer", None) is not None
    ):
        return "mha"
    return None


def _sub_pool_capacities(view: Any, page_size: int) -> tuple[int, int]:
    """Return ``(reserved_capacity, serving_capacity)`` in token slots."""
    arena = getattr(view, "_arena", None)
    sub_pool_name = getattr(view, "_sub_pool_name", None)
    if arena is not None and sub_pool_name is not None:
        replicas = int(getattr(view, "token_replicas", 1))
        reserved = (
            arena.extent_entries(sub_pool_name) * replicas // page_size
        ) * page_size - page_size
        serving = (
            arena.num_entries(sub_pool_name) * replicas // page_size
        ) * page_size - page_size
        return max(0, reserved), max(0, serving)
    serving = int(getattr(view, "size", 0))
    owner = getattr(view, "_post_capture_owner", None)
    return (int(owner._reserved_num_tokens) if owner is not None else serving), serving


def _is_post_capture(obj: Any) -> bool:
    if bool(getattr(obj, "post_capture_active", False)):
        return True
    arena = getattr(obj, "_arena", None)
    return arena is not None and bool(getattr(arena, "backed_after_capture", False))


def _build_kv_sub_pool(
    *,
    name: str,
    view: Any,
    window: Optional[int],
    mapping: dict[int, int],
    default_page_size: int,
) -> Optional[KVSubPoolView]:
    kind = _infer_kind(view)
    if kind is None:
        return None
    page_size = int(getattr(view, "page_size", default_page_size))
    reserved, serving = _sub_pool_capacities(view, page_size)
    dtype = view.dtype
    common = dict(
        name=name,
        kind=kind,
        window=window,
        page_size=page_size,
        dtype=dtype,
        store_dtype=getattr(view, "store_dtype", dtype),
        reserved_capacity=reserved,
        serving_capacity=serving,
        layer_mapping=MappingProxyType(dict(mapping)),
    )
    if kind == "mla":
        dim = getattr(view, "kv_cache_dim", None)
        return KVSubPoolView(
            **common,
            kv_buffers=MappingProxyType(
                {l: view.kv_buffer[idx] for l, idx in mapping.items()}
            ),
            kv_cache_dim=None if dim is None else int(dim),
        )
    return KVSubPoolView(
        **common,
        k_buffers=MappingProxyType(
            {l: view.k_buffer[idx] for l, idx in mapping.items()}
        ),
        v_buffers=MappingProxyType(
            {l: view.v_buffer[idx] for l, idx in mapping.items()}
        ),
    )


def _build_indexer_view(
    pool: Any,
    router: Any,
    sub_entries: list[tuple[Any, Optional[int], dict[int, int]]],
) -> Optional[IndexKeyPoolView]:
    # Unified pools bind INDEX_K_PART onto the layer router.
    index_view = router.part_view(INDEX_K_PART)
    if index_view is not None:
        indices = router.part_indices(INDEX_K_PART)
        return IndexKeyPoolView(
            page_size=int(index_view.index_page_size),
            layer_mapping=MappingProxyType(dict(indices)),
            buffers=MappingProxyType(
                {l: index_view.buffers[idx] for l, idx in indices.items()}
            ),
        )
    # Legacy DSA pools store index keys on the full-attention sub-pool.
    if not getattr(pool, "use_dsa", False):
        return None
    for view, window, mapping in sub_entries:
        if window is not None:
            continue
        index_cache = getattr(view, "index_key_cache", None)
        if index_cache is not None:
            buffers = {
                l: index_cache._kernel_view(index_cache.buffer[idx])
                for l, idx in mapping.items()
            }
        elif hasattr(view, "get_index_k_with_scale_buffer"):
            start = int(getattr(view, "start_layer", 0))
            buffers = {
                l: view.get_index_k_with_scale_buffer(idx + start)
                for l, idx in mapping.items()
            }
        else:
            continue
        page_size = int(
            getattr(
                view,
                "index_page_size",
                getattr(pool, "index_page_size", pool.page_size),
            )
        )
        return IndexKeyPoolView(
            page_size=page_size,
            layer_mapping=MappingProxyType(dict(mapping)),
            buffers=MappingProxyType(buffers),
        )
    return None


def _build_state_view(router: Any) -> Optional[StatePoolView]:
    state_view = router.part_view(STATE_PART)
    if state_view is None:
        return None
    mapping = router.part_indices(STATE_PART)
    if not mapping:
        return None
    spec_cls = getattr(state_view, "SpeculativeState", None)
    layers: dict[int, StateLayerView] = {}
    for layer_id in mapping:
        route = router.layer(layer_id, STATE_PART)
        state = route.view.mamba2_layer_cache(route.view_layer_id)
        is_spec = spec_cls is not None and isinstance(state, spec_cls)
        replayssm = {
            name: buf
            for name in _REPLAYSSM_FIELDS
            if (buf := getattr(state, name, None)) is not None
        }
        layers[layer_id] = StateLayerView(
            conv=tuple(state.conv),
            temporal=state.temporal,
            intermediate_conv_window=(
                tuple(state.intermediate_conv_window) if is_spec else ()
            ),
            intermediate_ssm=state.intermediate_ssm if is_spec else None,
            replayssm_buffers=(
                MappingProxyType(replayssm) if replayssm else _EMPTY_TENSOR_MAP
            ),
        )
    arena = getattr(state_view, "_arena", None)
    sub_pool_name = getattr(state_view, "_sub_pool_name", None)
    if arena is not None and sub_pool_name is not None:
        reserved = max(0, int(arena.extent_entries(sub_pool_name)) - 1)
        capacity = max(0, int(arena.num_entries(sub_pool_name)) - 1)
    else:
        capacity = reserved = int(state_view.size)
    return StatePoolView(
        capacity=capacity,
        reserved_capacity=reserved,
        layer_mapping=MappingProxyType(dict(mapping)),
        layers=MappingProxyType(layers),
    )


def build_pool_view(
    token_to_kv_pool: Any,
    req_to_token_pool: Any = None,
) -> PoolView:
    """Project a legacy or unified KV/state pool pair into a frozen `PoolView`."""
    req_to_token = getattr(req_to_token_pool, "req_to_token", None)
    router = getattr(token_to_kv_pool, "layer_router", None)
    if router is None:
        return PoolView(req_to_token=req_to_token)

    default_page_size = int(getattr(token_to_kv_pool, "page_size", 1))
    sub_pools: list[KVSubPoolView] = []
    sub_entries: list[tuple[Any, Optional[int], dict[int, int]]] = []
    for sp in router.sub_pools():
        if not sp.layer_ids:
            continue
        view = router.view(sp.name)
        mapping = {l: router.layer(l).route.index for l in sp.layer_ids}
        sp_view = _build_kv_sub_pool(
            name=sp.name,
            view=view,
            window=sp.window,
            mapping=mapping,
            default_page_size=default_page_size,
        )
        if sp_view is not None:
            sub_pools.append(sp_view)
            sub_entries.append((view, sp.window, mapping))

    return PoolView(
        requires_physical_ids=bool(
            getattr(token_to_kv_pool, "requires_physical_write_loc", False)
        ),
        post_capture_active=_is_post_capture(token_to_kv_pool)
        or any(_is_post_capture(v) for v, _, _ in sub_entries),
        req_to_token=req_to_token,
        sub_pools=tuple(sub_pools),
        indexer=_build_indexer_view(token_to_kv_pool, router, sub_entries),
        state=_build_state_view(router),
    )
