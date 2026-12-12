"""Routes a model layer to the sub-pool view that stores its KV.

Code outside the KV package reaches a layer's storage through a router: which
sub-pool and part hold it (`route`), the view and the layer id that view's
methods take (`layer`, or `read`, which first waits for a layer-wise load-back),
and the pool's token KV sub-pools in plan order (`sub_pools`). Parts other than
token KV, such as a request's recurrent state, are bound after construction
(`bind_part`) and reached by naming the part. Routes and sub-pools carry names,
never a lifetime.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any, Dict, Optional, Sequence, Tuple

import msgspec

from sglang.srt.mem_cache.kv.decl import KV_PART
from sglang.srt.mem_cache.kv.memory.views import MHAKVView

# MHA layouts that keep a token's heads as one row; unified MHA views label
# their token-major rows page_major.
_FLAT_MHA_LAYOUTS = ("nhd", "page_major")


class PartRoute(msgspec.Struct, frozen=True, kw_only=True):
    """Where one layer's KV lives."""

    sub_pool: str
    part: str
    # 0-based position of the layer among the layers the part's view holds.
    index: int
    # The attention window the layer reads over, when its sub-pool keeps one.
    window: Optional[int] = None


class KVLayer(msgspec.Struct, frozen=True, kw_only=True):
    """Reads use ``KVLayerRouter.read`` to wait for layer-wise load-back;
    writes use ``KVLayerRouter.layer`` without waiting."""

    route: PartRoute
    view: Any  # a type from kv.memory.views for the layouts that have one
    # The id the view's per-layer methods take, exactly as the view's callers
    # pass it today: a composite's local index, or a plain pool's model layer id.
    view_layer_id: int
    # Whether the layer's sub-pool is the router's owner, whose write ids are the
    # request's token ids; another token sub-pool writes at its own entry of the
    # batch's `window_locs`.
    owner: bool = True
    # A plain pool's own layer: the view is the pool, which takes the write loc
    # as the backend hands it and resolves it itself.
    plain: bool = False

    def key(self, scale: Optional[float] = None):
        if scale is None:
            return self.view.get_key_buffer(self.view_layer_id)
        return self.view.get_key_buffer(self.view_layer_id, scale)

    def value(self, scale: Optional[float] = None):
        if scale is None:
            return self.view.get_value_buffer(self.view_layer_id)
        return self.view.get_value_buffer(self.view_layer_id, scale)

    def kv(self):
        return self.view.get_kv_buffer(self.view_layer_id)

    def key_rows(self):
        """K for readers that address a row by page and row
        (`sglang.kernels.ops.kvcache.paged_rows`): a flat ``[slots, heads, dim]``
        buffer, or a ``[pages, page_size, heads, dim]`` view where the layout
        keeps a layer's rows by page: as a region of each page
        (`paged_kv_only`), or head-major."""
        if self.view.paged_kv_only:
            return self.view.get_paged_key_buffer(self.view_layer_id)
        return _rows_by_token(self.key())

    def value_rows(self):
        if self.view.paged_kv_only:
            return self.view.get_paged_value_buffer(self.view_layer_id)
        return _rows_by_token(self.value())

    def kv_rows(self):
        return self.key_rows(), self.value_rows()

    def kv_scales(self):
        return self.view.get_kv_scale_buffer(self.view_layer_id)

    def dequant_workspace(self):
        return self.view.get_dequant_workspace()

    def store(self, layer, loc_info, cache_k, cache_v, *args, **kwargs) -> None:
        """Writes the layer's K and V at the ids of its sub-pool: the owner's
        (`full_loc`, else `loc`) or its window sub-pool's entry of
        `window_locs`, as the attention backend bound them for the batch."""
        if self.plain:
            self.view.set_kv_buffer(layer, loc_info, cache_k, cache_v, *args, **kwargs)
            return
        from sglang.srt.mem_cache.kv.memory.views import MLAKVView

        write_loc = self._write_loc(layer, loc_info)
        if isinstance(self.view, MLAKVView):
            self.view.set_kv_buffer(
                layer,
                write_loc,
                cache_k,
                cache_v,
                layer_id_override=self.view_layer_id,
            )
            return
        self.view.set_kv_buffer(
            layer,
            write_loc,
            cache_k,
            cache_v,
            *args,
            layer_id_override=self.view_layer_id,
            **kwargs,
        )

    def store_prefix(
        self, layer, loc_info, commit_lens, cache_k, cache_v, *args, **kwargs
    ) -> None:
        """Commit each request's live prefix using this layer's physical ids."""
        from sglang.srt.mem_cache.memory_pool import unwrap_write_loc

        write_loc = loc_info if self.plain else self._write_loc(layer, loc_info)
        loc, _, _ = unwrap_write_loc(write_loc)
        if not self.plain:
            kwargs["layer_id_override"] = self.view_layer_id
        self.view.set_kv_buffer_prefix_valid(
            layer, loc, commit_lens, cache_k, cache_v, *args, **kwargs
        )

    def store_mla(self, layer, loc_info, cache_k_nope, cache_k_rope) -> None:
        if self.plain:
            self.view.set_mla_kv_buffer(layer, loc_info, cache_k_nope, cache_k_rope)
            return
        self.view.set_mla_kv_buffer(
            layer,
            self._write_loc(layer, loc_info),
            cache_k_nope,
            cache_k_rope,
            layer_id_override=self.view_layer_id,
        )

    def store_mla_prefix(
        self, layer, loc_info, commit_lens, cache_k_nope, cache_k_rope
    ) -> None:
        from sglang.srt.mem_cache.memory_pool import unwrap_write_loc

        write_loc = loc_info if self.plain else self._write_loc(layer, loc_info)
        loc, _, _ = unwrap_write_loc(write_loc)
        kwargs = {} if self.plain else {"layer_id_override": self.view_layer_id}
        self.view.set_mla_kv_buffer_prefix_valid(
            layer, loc, commit_lens, cache_k_nope, cache_k_rope, **kwargs
        )

    def _write_loc(self, layer, loc_info):
        # Imported here: memory_pool imports this module for its routers.
        from sglang.srt.mem_cache.memory_pool import (
            KVWriteLoc,
            unwrap_write_loc,
            write_loc_is_physical,
        )

        loc, window_locs, owner_loc = unwrap_write_loc(loc_info)
        if self.owner:
            ids = owner_loc if owner_loc is not None else loc
        else:
            # A window layer writes at its own sub-pool's write ids.
            assert window_locs is not None and self.route.sub_pool in window_locs, (
                f"layer {layer.layer_id} writes window sub-pool "
                f"{self.route.sub_pool!r}, but the attention backend bundled "
                f"write ids for {sorted(window_locs or ())}"
            )
            ids = window_locs[self.route.sub_pool]
        return KVWriteLoc(ids, physical=write_loc_is_physical(loc_info))

    def read_mla(self, layer, loc, dst_dtype=None):
        """Read ids arrive translated at their production site."""
        if self.plain:
            return self.view.get_mla_kv_buffer(layer, loc, dst_dtype)
        return self.view.get_mla_kv_buffer(
            layer, loc, dst_dtype, layer_id_override=self.view_layer_id
        )


def _rows_by_token(buffer):
    # A static pool's 4-D buffer is head-major (SGLANG_USE_HND_KVCACHE):
    # [pages, heads, page_size, dim], as `paged_kv_view` reads it.
    return buffer.transpose(1, 2) if buffer.dim() == 4 else buffer


def paged_row_layout(view) -> Optional[str]:
    """The layout in which ``view`` keeps a layer's K and V rows by page:
    ``"paged_kv_only"``, or an MHA pool's ``kv_cache_layout`` such as head-major
    ``"hnd"`` or AITER's ``"vectorized_5d"``. None when `KVLayer.key` and
    `KVLayer.value` give one row per token."""
    if view.paged_kv_only:
        return "paged_kv_only"
    if isinstance(view, MHAKVView) and view.kv_cache_layout not in _FLAT_MHA_LAYOUTS:
        return view.kv_cache_layout
    return None


class PublicSubPool(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    # Model layer ids routed to this sub-pool, in the order the pool declares them.
    layer_ids: Tuple[int, ...]
    # The attention window its layers read over, when it keeps one.
    window: Optional[int] = None


class KVLayerRouter:
    """Routes the layers of one pool to its sub-pool views.

    Holds the pool for its layer-wise load-back counter, which a host transfer
    registers after construction, and its ``start_layer``. Token KV reads wait
    on that counter whenever it is set; reads of the bound parts wait on it only
    once the host stack restores them layer by layer too
    (`load_parts_layer_wise`)."""

    def __init__(
        self,
        pool,
        *,
        sub_pools: Tuple[PublicSubPool, ...],
        views: Dict[str, Any],
        layers: Dict[int, KVLayer],
        roles: Optional[Dict[str, str]] = None,
    ):
        self._pool = pool
        self._sub_pools = sub_pools
        self._by_name = {sub_pool.name: sub_pool for sub_pool in sub_pools}
        # Attention roles consumers ask for (the sliding-window layers' role)
        # and the sub-pool that plays each.
        self._roles = dict(roles or {})
        self._views = views
        self._layers = layers
        self._part_layers: Dict[Tuple[int, str], KVLayer] = {}
        self._part_layer_ids: Dict[str, Tuple[int, ...]] = {}
        self._part_views: Dict[str, Any] = {}
        self._parts_load_layer_wise = False

    @classmethod
    def from_layer_maps(
        cls,
        pool,
        layer_maps: Sequence[Tuple[str, Any, Dict[int, int]]],
        *,
        owner: Optional[str] = None,
        roles: Optional[Dict[str, str]] = None,
        windows: Optional[Dict[str, Optional[int]]] = None,
    ) -> KVLayerRouter:
        """A composite's router: per sub-pool, in plan order, its name, its
        view, and each routed model layer's index in that view, which is also
        the id the composite passes the view today. ``owner`` names the
        sub-pool whose write ids are the request's token ids (default: the
        first); ``windows`` the attention window of each window sub-pool. No
        layer maps build a router without token KV, for parts to be bound to."""
        if owner is None and layer_maps:
            owner = layer_maps[0][0]
        windows = windows or {}
        layers: Dict[int, KVLayer] = {}
        for name, view, indices in layer_maps:
            for layer_id, index in indices.items():
                layers[layer_id] = KVLayer(
                    route=PartRoute(
                        sub_pool=name,
                        part=KV_PART,
                        index=index,
                        window=windows.get(name),
                    ),
                    view=view,
                    view_layer_id=index,
                    owner=name == owner,
                )
        return cls(
            pool,
            sub_pools=tuple(
                PublicSubPool(
                    name=name, layer_ids=tuple(indices), window=windows.get(name)
                )
                for name, _, indices in layer_maps
            ),
            views={name: view for name, view, _ in layer_maps},
            layers=layers,
            roles=roles,
        )

    def bind_part(
        self,
        *,
        sub_pool: str,
        part: str,
        view: Any,
        indices: Dict[int, int],
        view_layer_ids: Optional[Dict[int, int]] = None,
    ) -> None:
        """Routes a part other than token KV: each model layer's index in the
        part's view, and the id the view's methods take when it is not that
        index. A part held once per request rather than per layer is routed
        at the layer whose load-back restores it."""
        assert part != KV_PART and part not in self._part_layer_ids, part
        for layer_id, index in indices.items():
            self._part_layers[(layer_id, part)] = KVLayer(
                route=PartRoute(sub_pool=sub_pool, part=part, index=index),
                view=view,
                view_layer_id=(
                    index if view_layer_ids is None else view_layer_ids[layer_id]
                ),
            )
        self._part_layer_ids[part] = tuple(sorted(indices))
        self._part_views[part] = view

    def part_indices(self, part: str) -> Dict[int, int]:
        """Each routed layer's index in the bound part's view."""
        return {
            layer_id: self._part_layers[(layer_id, part)].route.index
            for layer_id in self._part_layer_ids.get(part, ())
        }

    def part_view(self, part: str) -> Optional[Any]:
        """The view a bound part's layers share, or None when no part of that
        name is bound."""
        return self._part_views.get(part)

    def load_parts_layer_wise(self) -> None:
        """The host stack restores the bound parts layer by layer, as it does
        token KV: from now on their reads wait on the load-back counter."""
        self._parts_load_layer_wise = True

    def route(self, layer_id: int, part: str = KV_PART) -> PartRoute:
        return self.layer(layer_id, part).route

    def layer(self, layer_id: int, part: str = KV_PART) -> KVLayer:
        """The layer's view, without waiting for a load-back: for writes and
        for what a backend caches at init."""
        if part != KV_PART:
            return self._part_layers[(layer_id, part)]
        return self._layers[layer_id]

    def read(self, layer_id: int, part: str = KV_PART) -> KVLayer:
        """`layer`, once a layer-wise host load-back has brought the layer in."""
        self._wait(layer_id, part)
        return self.layer(layer_id, part)

    def wait_for_part(self, part: str) -> None:
        """Waits until a load-back has brought in every layer of the part on
        this stage; layers land in order, so until its last. A part with no
        layer on this stage (a pipeline stage without state layers) waits for
        nothing."""
        layer_ids = self._part_layer_ids[part]
        if layer_ids:
            self._wait(layer_ids[-1], part)

    def _wait(self, layer_id: int, part: str) -> None:
        counter = self._pool.layer_transfer_counter
        if counter is not None and (part == KV_PART or self._parts_load_layer_wise):
            counter.wait_until(layer_id - self._pool.start_layer)

    def sub_pools(self) -> Tuple[PublicSubPool, ...]:
        """The token KV sub-pools; bound parts are not listed."""
        return self._sub_pools

    def sub_pool(self, name: str) -> Optional[PublicSubPool]:
        """The named sub-pool (or the one playing the named role), or None
        when the pool has none by that name."""
        return self._by_name.get(self._roles.get(name, name))

    def routes_to(self, sub_pool: str) -> bool:
        """Whether some layer's KV lives in the named sub-pool."""
        found = self.sub_pool(sub_pool)
        return found is not None and len(found.layer_ids) > 0

    def plays(self, layer_id: int, role: str) -> bool:
        """Whether the layer's KV lives in the sub-pool playing ``role`` (or
        named ``role``): a role names the sub-pool by what it does, while a
        layer's route names it by what it is."""
        found = self.sub_pool(role)
        return found is not None and self.route(layer_id).sub_pool == found.name

    def storage_name(self, sub_pool: str) -> str:
        """Backing sub-pool for an attention role, including routed drafts."""
        if self._pool.requires_physical_write_loc:
            return self.view(sub_pool)._sub_pool_name
        return self._roles.get(sub_pool, sub_pool)

    def view(self, sub_pool: str) -> Any:
        return self._views[self._roles.get(sub_pool, sub_pool)]

    def wrapped_view(self) -> Optional[Any]:
        """The one token KV view the pool wraps, when all its token KV lives in
        a single sub-pool view other than the pool itself (its other layers
        hold none); None for a pool that is its own view or spreads its layers
        over several sub-pools."""
        if len(self.sub_pools()) != 1:
            return None
        view = self.view(self.sub_pools()[0].name)
        return None if view is self._pool else view

    def layer_ids(self) -> Tuple[int, ...]:
        """Every routed model layer id, ascending."""
        return tuple(sorted(lid for sp in self.sub_pools() for lid in sp.layer_ids))

    @cached_property
    def paged_kv_only(self) -> bool:
        """Whether some token KV sub-pool gives its rows only by page
        (`KVLayoutView.paged_kv_only`), so a writer that addresses a row by its
        slot alone cannot serve this pool."""
        return any(self.view(sp.name).paged_kv_only for sp in self.sub_pools())

    @cached_property
    def flat_token_rows(self) -> bool:
        """Whether every token KV sub-pool keeps each layer's K and V as one row
        per token in the buffers `KVLayer.key` and `KVLayer.value` give, so a
        writer may address a token's row by its slot (`paged_row_layout`)."""
        return all(
            paged_row_layout(self.view(sp.name)) is None for sp in self.sub_pools()
        )


class PlainPoolRouter(KVLayerRouter):
    """Lazily route model layer ids without requiring a layer count;
    the pool applies its own ``start_layer`` offset."""

    def __init__(self, pool, name: str):
        super().__init__(pool, sub_pools=(), views={name: pool}, layers={})
        self._name = name

    def layer(self, layer_id: int, part: str = KV_PART) -> KVLayer:
        if part != KV_PART:
            return super().layer(layer_id, part)
        kv = self._layers.get(layer_id)
        if kv is None:
            kv = self._layers[layer_id] = KVLayer(
                route=PartRoute(
                    sub_pool=self._name,
                    part=KV_PART,
                    index=layer_id - self._pool.start_layer,
                ),
                view=self._pool,
                view_layer_id=layer_id,
                plain=True,
            )
        return kv

    def sub_pools(self) -> Tuple[PublicSubPool, ...]:
        start = self._pool.start_layer
        return (
            PublicSubPool(
                name=self._name,
                layer_ids=tuple(range(start, start + self._pool.layer_num)),
            ),
        )

    def sub_pool(self, name: str) -> Optional[PublicSubPool]:
        return self.sub_pools()[0] if name == self._name else None
