"""The token KV cache of a unified pool.

`RoutedKVCache` is what attention backends, HiCache and the scheduler hold as a
unified pool's `token_to_kv_pool`, for every set of sub-pools: each layer's
reads and writes go to the view of the sub-pool its route names, with the
layer id that view takes. It holds the views and the routes, never the
allocator: write ids arrive already in each sub-pool's id space, and the id
spaces are the allocator's (`ChainAllocator.id_spaces`).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from sglang.srt.mem_cache.kv.decl import INDEX_K_PART
from sglang.srt.mem_cache.kv.memory.arena import KVArena
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.kv.sizing import check_bs1_floor
from sglang.srt.mem_cache.memory_pool import KVCache


class RoutedKVCache(KVCache):
    """Routes every layer of a unified pool to its sub-pool's view.

    ``layer_maps`` lists the token KV sub-pools in plan order: each one's name,
    its view, and each routed model layer's index in that view, which is also
    the layer id the view's methods take. ``owner`` names the sub-pool whose
    write ids arrive in ``loc``. The owner's view answers for the pool where
    one answer serves every layer (the value head dim, the quantization method,
    the buffers a host stack anchors on); a fused draft that routes no layer to
    the owner has the first routed view answer instead.
    """

    # Every view's write door takes physical ids, in its sub-pool's id space.
    requires_physical_write_loc = True

    def __init__(
        self,
        *,
        arena: KVArena,
        owner: str,
        layer_maps: Sequence[Tuple[str, Any, Dict[int, int]]],
        page_size: int,
        start_layer: int,
        end_layer: Optional[int],
        size: int,
        head_num: int,
        head_dim: int,
        bs1_floor_terms: Sequence[Tuple[str, int]] = (),
        roles: Optional[Dict[str, str]] = None,
        windows: Optional[Dict[str, Optional[int]]] = None,
    ):
        # KVCache.__init__ allocates buffers; these views alias the arena,
        # which owns the memory.
        self._arena = arena
        # Checked again on the final budget when the arena is backed after
        # capture; a draft over the target's arena leaves it to the target.
        self._bs1_floor_terms = tuple(bs1_floor_terms)
        self._owner = owner
        self._roles = dict(roles or {})
        self._windows = dict(windows or {})
        self._layer_maps = tuple(layer_maps)
        views = {name: view for name, view, _ in self._layer_maps}
        self._owner_view = views.get(owner, self._layer_maps[0][1])
        self.page_size = page_size
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.size = size
        self.head_num = head_num
        self.head_dim = head_dim
        self.layer_num = sum(len(indices) for _, _, indices in self._layer_maps)
        self.device = arena.device
        self.dtype = self._owner_view.dtype
        self.store_dtype = self._owner_view.store_dtype
        for name, view, indices in self._layer_maps:
            if not indices:
                continue
            assert (view.dtype, view.store_dtype) == (self.dtype, self.store_dtype), (
                f"sub-pool {name!r} stores {view.store_dtype} for {view.dtype}; the "
                f"owner stores {self.store_dtype} for {self.dtype}"
            )
        self.layer_transfer_counter = None
        self.custom_mem_pool = arena.custom_mem_pool
        self.enable_custom_mem_pool = self.custom_mem_pool is not None
        self.mem_usage = 0.0  # the arena logs the real size

    def _build_layer_router(self) -> KVLayerRouter:
        return KVLayerRouter.from_layer_maps(
            self,
            self._layer_maps,
            owner=self._owner,
            roles=self._roles,
            windows=self._windows,
        )

    def id_spaces(self):
        raise NotImplementedError(
            "a unified pool's sub-pools name slots through its allocator's "
            "tables: read them from the allocator or the runner's `RunnerIds`"
        )

    # -- the arena --

    @property
    def backing_owner(self):
        return self._arena

    @property
    def post_capture_active(self) -> bool:
        return self._arena.backed_after_capture

    @property
    def post_capture_backed_bytes(self) -> int:
        return self._arena.backed_bytes

    def ensure_backed_tokens(self, num_tokens: int) -> None:
        """Ensure the first ``num_tokens`` owner entries are physically backed."""
        if not self.post_capture_active:
            return
        owner_band = self._arena.band(self._owner)
        units = max(
            1,
            (int(num_tokens) + owner_band.unit_entries - 1) // owner_band.unit_entries,
        )
        self._arena.ensure_prefix_bytes(
            min(self._arena.total_bytes, units * owner_band.unit_bytes)
        )

    def _narrowable_views(self):
        layer_maps = getattr(self, "_layer_maps", ())
        if not layer_maps:
            return []
        views = [view for _, view, _ in layer_maps]
        index_view = self._index_view()
        if index_view is not None:
            views.append(index_view)
        return views

    @contextmanager
    def backed_prefix_view(self, num_tokens: int):
        """Expose only the backed prefix of every routed view to whole-buffer reads."""
        if not self.post_capture_active:
            yield
            return
        self.ensure_backed_tokens(num_tokens)
        views = self._narrowable_views()
        saved = [(v, v._backed_view_rows) for v in views]
        for v in views:
            v._backed_view_rows = v._backed_row_count()
        try:
            yield
        finally:
            for v, prev in saved:
                v._backed_view_rows = prev

    def refresh_after_backing_finalize(self) -> None:
        """Narrow all routed views to the finalized arena size without moving
        data pointers or strides."""
        for view in self._narrowable_views():
            view.narrow_to_backed()
        if hasattr(self, "_owner"):
            self.size = self._arena.num_entries(self._owner) - 1

    def finalize_backing(self, config) -> None:
        """Back the final byte budget the configurator chose after capture."""
        total_bytes = config.unified_memory_pool_bytes
        if total_bytes is None:
            raise ValueError(
                "backing the KV arena after capture requires "
                "config.unified_memory_pool_bytes"
            )
        check_bs1_floor(
            total_bytes=int(total_bytes),
            floor_terms=self._bs1_floor_terms,
            where="RoutedKVCache.finalize_backing",
        )
        self._arena.finalize_backing(int(total_bytes))
        self.refresh_after_backing_finalize()

    # -- answers of the owner's view --

    def get_kv_size_bytes(self):
        return self._owner_view.get_kv_size_bytes()

    def get_kv_buffer_shape(self):
        # The stage's first layer may hold no token KV (a recurrent layer), so
        # the owner's view, which holds the stage's token KV, answers the shape.
        return self._owner_view.get_kv_buffer_shape()

    def get_contiguous_buf_infos(self):
        return self._owner_view.get_contiguous_buf_infos()

    def get_kv_cache_quant_method(self):
        """The first quantized view's method, else the views' unquantized one."""
        fallback = None
        for _, view, _ in self._layer_maps:
            quant_method = view.get_kv_cache_quant_method()
            if quant_method is None:
                continue
            if quant_method.name != "unquantized":
                return quant_method
            fallback = quant_method
        return fallback

    def get_v_head_dim(self):
        view = self._owner_view
        return view.get_value_buffer(view.start_layer).shape[-1]

    # -- per-layer reads and writes, through the layer's route --

    def get_key_buffer(self, layer_id: int, scale: Optional[float] = None):
        return self.layer_router.read(layer_id).key(scale)

    def get_value_buffer(self, layer_id: int, scale: Optional[float] = None):
        return self.layer_router.read(layer_id).value(scale)

    def get_kv_buffer(self, layer_id: int):
        return self.layer_router.read(layer_id).kv()

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ):
        """Write ids arrive physical, in the routed sub-pool's id space: the
        owner's in ``full_loc`` (else ``loc``), a window sub-pool's at its own
        entry of ``window_locs``, all bound once per forward by the attention
        backend."""
        self.layer_router.layer(layer.layer_id).store(
            layer, loc_info, cache_k, cache_v, k_scale, v_scale, dcp_kv_mask=dcp_kv_mask
        )

    def set_mla_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
    ):
        self.layer_router.layer(layer.layer_id).store_mla(
            layer, loc_info, cache_k_nope, cache_k_rope
        )

    def set_mla_kv_buffer_prefix_valid(
        self, layer, loc_info, commit_lens, cache_k_nope, cache_k_rope
    ):
        self.layer_router.layer(layer.layer_id).store_mla_prefix(
            layer, loc_info, commit_lens, cache_k_nope, cache_k_rope
        )

    def get_mla_kv_buffer(
        self,
        layer,
        loc: torch.Tensor,
        dst_dtype: Optional[torch.dtype] = None,
    ):
        # Read ids arrive translated at their production site; the pool never
        # translates.
        return self.layer_router.read(layer.layer_id).read_mla(layer, loc, dst_dtype)

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        raise NotImplementedError(
            "a unified pool compacts per sub-pool: its allocator moves units "
            "in the arena"
        )

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        raise NotImplementedError(
            "a unified pool's retraction copies go through its allocator, "
            "which maps the ids per sub-pool"
        )

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        raise NotImplementedError(
            "a unified pool's retraction copies go through its allocator, "
            "which maps the ids per sub-pool"
        )

    # -- latent row format and the indexer keys a layer keeps beside its KV --

    def _index_view(self):
        """The view of the indexer keys token layers keep beside their KV, or
        None when no layer keeps any."""
        return self.layer_router.part_view(INDEX_K_PART)

    @property
    def use_dsa(self) -> bool:
        return self._index_view() is not None

    @property
    def dsa_kv_cache_store_fp8(self) -> bool:
        return bool(getattr(self._owner_view, "dsa_kv_cache_store_fp8", False))

    @property
    def kv_scale_ue8m0(self) -> bool:
        return bool(getattr(self._owner_view, "kv_scale_ue8m0", False))

    @property
    def kv_cache_dim(self):
        return getattr(self._owner_view, "kv_cache_dim", None)

    @property
    def quant_block_size(self):
        return getattr(self._owner_view, "quant_block_size", None)

    def _index_attr(self, name: str, default=None):
        view = self._index_view()
        return default if view is None else getattr(view, name)

    @property
    def index_head_dim(self):
        return self._index_attr("index_head_dim")

    @property
    def index_kpool(self) -> int:
        return self._index_attr("index_kpool", 1)

    @property
    def index_kpool_compress(self) -> bool:
        return self._index_attr("index_kpool_compress", False)

    @property
    def tail_extra_slots(self) -> int:
        return self._index_attr("tail_extra_slots", 0)

    @property
    def index_page_size(self) -> int:
        return self._index_attr("index_page_size", self.page_size)

    @property
    def use_fp4_indexer(self) -> bool:
        return self._index_attr("use_fp4_indexer", False)

    @property
    def index_bytes_per_token(self):
        return self._index_attr("index_bytes_per_token")

    @property
    def index_key_bytes_per_token(self):
        return self._index_attr("index_key_bytes_per_token")

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        route = self.layer_router.read(layer_id, INDEX_K_PART)
        return route.view.get_index_k_with_scale_buffer(route.view_layer_id)

    def get_broadcastable_index_k_with_scale_buffer(self, layer_id: int):
        return self.get_index_k_with_scale_buffer(layer_id)

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        return None

    def get_index_k_scale_buffer(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ):
        route = self.layer_router.read(layer_id, INDEX_K_PART)
        return route.view.get_index_k_scale_buffer(
            route.view_layer_id, seq_len_tensor, page_indices, seq_len_sum, max_seq_len
        )

    def set_index_k_scale_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        route = self.layer_router.layer(layer_id, INDEX_K_PART)
        route.view.set_index_k_scale_buffer(
            route.view_layer_id, loc, index_k, index_k_scale
        )
