"""The MLA views: per-layer latent rows of a token sub-pool's units, read from
its unit layout over a band of a `KVArena`, and the store paths into them."""

from functools import cached_property
from typing import TYPE_CHECKING, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.kvcache.mla_buffer import (
    get_mla_kv_buffer_triton,
    set_mla_kv_buffer_triton,
)
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.decl import (
    INDEX_K_PART,
    KV_PART,
    MLAGeometry,
    PartDecl,
    latent_rows_refusal,
)
from sglang.srt.mem_cache.kv.layout.base import (
    HostPoolOptions,
    band_units,
    check_physical_id_bound,
    check_rows_form,
    layer_rows,
)
from sglang.srt.mem_cache.kv.layout.unit import LAYER_MAJOR, UnitLayout, rows_view
from sglang.srt.mem_cache.kv.memory.views import MLAKVView
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.layout.token_major import store_dtype_for
from sglang.srt.mem_cache.memory_pool import (
    _prefix_valid_mla_write_loc,
    unwrap_write_loc,
    write_loc_is_physical,
)
from sglang.srt.utils.async_probe import maybe_detect_oob

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import LayerDoneCounter
    from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo
    from sglang.srt.mem_cache.kv.memory.arena import KVArena


def rank_replicated(layout: UnitLayout) -> bool:
    """Whether every rank stores the same bytes in ``layout``'s units, so one
    rank may store their pages for all: each row is a latent (the KV part's
    ``kv`` rows, the target's or a draft's) or the target's indexer keys and
    their scales (``index_k``), which every rank computes from replicated
    weights. Any other row, a fused MHA draft's per-rank K and V heads or a
    part kept beside them, may differ per rank. A part beyond the target's
    layers takes neither name (`plan_kv_storage`)."""
    return all(
        (rows.part == KV_PART and rows.family == "kv")
        or (rows.owner == "target" and rows.part == INDEX_K_PART)
        for rows in layout.types
    )


class MLAView(MLAKVView):
    """One MLA sub-pool's per-layer latent rows over its band of a `KVArena`,
    read from the sub-pool's unit layout: ``(rows, 1, kv_lora_rank +
    qk_rope_head_dim)`` tensors whose slot stride is the whole entry, indexed by
    the physical token id; or, where each layer's rows are a region of a page
    laid out layer by layer, ``(pages, page_size, 1, ...)`` tensors read by
    page (`paged_kv_only`). V is a prefix slice of the same row, as wide as the
    layout's value width. The arena owns, moves and zeroes the bytes; writes
    take physical ids in this sub-pool's id space, already resolved under DCP
    by the write translation.

    Its per-layer methods take the view's layer index (the router's
    ``KVLayer.view_layer_id``).
    """

    requires_physical_write_loc = True
    # The write translation collapses a DCP-widened id and sends rows this rank
    # does not own to the padding sink, so a write id names a stored row.
    write_loc_is_dcp_resolved = True
    dcp_replicated = False
    use_dsa = False
    dsa_kv_cache_store_fp8 = False
    kv_scale_buffer = None
    # A latent row is one span; it has no head layout for PD peers to match.
    kv_cache_layout = None
    layer_shard_enabled = False
    hicache_write_back_staging = None
    post_capture_active = False
    host_capacity_tokens: Optional[int] = None
    host_capacity_bytes: Optional[int] = None
    # Set by HiCache when it stages write-backs for this view.
    hicache_write_back_staging: Optional[
        torch.Tensor | Tuple[torch.Tensor, torch.Tensor]
    ] = None
    enable_custom_mem_pool = False
    custom_mem_pool = None
    allocation_label = None
    mem_usage = 0.0  # the arena logs the real size

    def __init__(
        self,
        *,
        arena: "KVArena",
        sub_pool: str,
        layout: UnitLayout,
        geometry: MLAGeometry,
        model_layer_ids: Tuple[int, ...],
    ):
        self.paged_kv_only = layout.strategy == LAYER_MAJOR
        reason = latent_rows_refusal(geometry, layer_major=self.paged_kv_only)
        if reason is not None:
            raise ValueError(reason)
        self.storage_rank_replicated = rank_replicated(layout)
        # A band only a fused draft writes holds no target latents to read.
        self.value_width = (
            layout.rows(part=KV_PART, family="kv").value_width
            if model_layer_ids
            else None
        )
        self._arena = arena
        self._sub_pool_name = sub_pool
        page_size = layout.page_size
        self.num_pages = arena.extent_entries(sub_pool) // page_size
        self.page_bytes = layout.page_bytes
        # Rows 0..page_size-1 are the padding sink; physical ids run to the rows.
        self.size = self.num_pages * page_size - page_size
        self.page_size = page_size
        self.dtype = geometry.kv_cache_dtype
        self.store_dtype = store_dtype_for(geometry.kv_cache_dtype)
        self.device = arena.device
        self.kv_lora_rank = geometry.kv_lora_rank
        self.qk_rope_head_dim = geometry.qk_rope_head_dim
        self.kv_cache_dim = geometry.kv_lora_rank + geometry.qk_rope_head_dim
        self.layer_num = len(model_layer_ids)
        # Addressed by the 0..N-1 index of its layers.
        self.start_layer = 0
        self.end_layer = self.layer_num - 1
        self.model_layer_ids = tuple(model_layer_ids)
        self.kv_buffer = layer_rows(
            arena,
            sub_pool=sub_pool,
            layout=layout,
            family="kv",
            layer_ids=self.model_layer_ids,
        )
        self.layer_transfer_counter: Optional[LayerDoneCounter] = None
        self.data_ptrs = torch.tensor(
            [x.data_ptr() for x in self.kv_buffer],
            dtype=torch.uint64,
            device=self.device,
        )

    # -- what the view is --

    def id_spaces(self) -> "dict[str, IdSpace]":
        """The view's own ids; under unified memory its allocator's tables
        name the slots instead (`ChainAllocator.id_spaces`)."""
        return {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}

    @cached_property
    def layer_router(self) -> KVLayerRouter:
        # A view is one sub-pool, its own router's only view.
        return PlainPoolRouter(self, IdSpaceKind.FULL)

    @property
    def grow_direction(self) -> str:
        """Which end of the arena this sub-pool's band grows from."""
        return self._arena.band(self._sub_pool_name).grow_direction

    def get_kv_cache_quant_method(self):
        return None  # MLA rows carry no KV quantization method

    def get_kv_size_bytes(self) -> int:
        return 0  # the arena logs the total; per-sub-pool would double-count

    def get_kv_buffer_shape(self) -> Tuple[torch.Size, torch.Size]:
        return (
            self.kv_buffer[0].shape,
            self.kv_buffer[0][..., : self.kv_lora_rank].shape,
        )

    def maybe_get_custom_mem_pool(self):
        return self.custom_mem_pool

    def register_layer_transfer_counter(self, counter: "LayerDoneCounter") -> None:
        self.layer_transfer_counter = counter

    # -- reads --

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self._latents(layer_id, paged=False)

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self._latents(layer_id, paged=False)[..., : self.value_width]

    def get_paged_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self._latents(layer_id, paged=True)

    def get_paged_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self._latents(layer_id, paged=True)[..., : self.value_width]

    def _latents(self, layer_id: int, *, paged: bool) -> torch.Tensor:
        """One layer's latent rows once a layer-wise load-back has brought
        them in: one run of rows, or (``paged``) by page, as the view keeps
        them."""
        check_rows_form(self, paged=paged)
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id)
        return self._typed(self.kv_buffer[layer_id])

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.get_key_buffer(layer_id), self.get_value_buffer(layer_id)

    def _typed(self, buffer: torch.Tensor) -> torch.Tensor:
        # FP8 rows are stored as bytes; readers see the cache dtype.
        if self.store_dtype != self.dtype:
            return buffer.view(self.dtype)
        return buffer

    def get_mla_kv_buffer(
        self,
        layer,
        loc: torch.Tensor,
        dst_dtype: Optional[torch.dtype] = None,
        layer_id_override: Optional[int] = None,
    ):
        """The NoPE and RoPE parts of the rows at ``loc``, cast to
        ``dst_dtype`` (default: the cache dtype)."""
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        # The gather addresses rows in either form.
        kv_buffer = self._latents(layer_id, paged=self.paged_kv_only)
        dst_dtype = dst_dtype or self.dtype
        cache_k_nope = torch.empty(
            (loc.shape[0], 1, self.kv_lora_rank),
            dtype=dst_dtype,
            device=kv_buffer.device,
        )
        cache_k_rope = torch.empty(
            (loc.shape[0], 1, self.qk_rope_head_dim),
            dtype=dst_dtype,
            device=kv_buffer.device,
        )
        get_mla_kv_buffer_triton(kv_buffer, loc, cache_k_nope, cache_k_rope)
        return cache_k_nope, cache_k_rope

    # -- writes --

    def _check_write_loc(self, loc_info, loc: torch.Tensor, where: str) -> None:
        if not write_loc_is_physical(loc_info):
            raise ValueError(
                f"{where}: write loc is not marked physical. Hand the view "
                "KVWriteLoc(loc, physical=True) with ids in its sub-pool's space."
            )
        maybe_detect_oob(loc, 0, self.size + self.page_size, where)

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ) -> None:
        """Stores whole latent rows (NoPE and RoPE concatenated)."""
        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_write_loc(loc_info, loc, "set_kv_buffer (MLA view)")
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)
        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
        if cache_k.stride(-1) != 1:
            cache_k = cache_k.contiguous()
        # Every loc is written, the padding sink included.
        set_mla_kv_buffer_triton(
            self.kv_buffer[layer_id], loc, cache_k, None, reserved_skip_index=-1
        )

    def set_mla_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ) -> None:
        """Stores the NoPE and RoPE parts of latent rows."""
        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_write_loc(loc_info, loc, "set_mla_kv_buffer (MLA view)")
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        if cache_k_nope.dtype != self.dtype:
            cache_k_nope = cache_k_nope.to(self.dtype)
            if cache_k_rope is not None and cache_k_rope.numel() > 0:
                cache_k_rope = cache_k_rope.to(self.dtype)
        if self.store_dtype != self.dtype:
            cache_k_nope = cache_k_nope.view(self.store_dtype)
            if cache_k_rope is not None and cache_k_rope.numel() > 0:
                cache_k_rope = cache_k_rope.view(self.store_dtype)
        set_mla_kv_buffer_triton(
            self.kv_buffer[layer_id], loc, cache_k_nope, cache_k_rope
        )

    def set_mla_kv_buffer_prefix_valid(
        self,
        layer,
        loc_2d,
        commit_lens,
        cache_k_nope,
        cache_k_rope,
        layer_id_override=None,
    ):
        self.set_mla_kv_buffer(
            layer,
            _prefix_valid_mla_write_loc(loc_2d, commit_lens, cache_k_nope),
            cache_k_nope,
            cache_k_rope,
            layer_id_override=layer_id_override,
        )

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        raise NotImplementedError(
            "a unified pool moves whole units in its arena; a per-slot move "
            "would corrupt the entries"
        )

    # -- host transfer and PD --

    def host_layout(self):
        """The per-layer host projection: the target's latent rows."""
        (info,) = self.get_device_pool_infos()
        return MLAHostLayout(
            buffer_info=info.buffer_info,
            capacity=self.size
            if self.host_capacity_tokens is None
            else self.host_capacity_tokens,
            start_layer=self.start_layer,
            end_layer=self.end_layer,
            write_back_staging=self.hicache_write_back_staging,
        )

    def get_device_pool_infos(self) -> "tuple[DevicePoolInfo, ...]":
        """The view's buffers, as host assembly reads them."""
        from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo, MLABufferInfo
        from sglang.srt.mem_cache.hicache_storage import PoolName

        info = MLABufferInfo(
            buffers=tuple(self.kv_buffer),
            data_ptrs=self.data_ptrs,
            layer_indices=tuple(range(self.layer_num)),
            device_layer_num=self.layer_num,
            page_size=self.page_size,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            kv_cache_dim=self.kv_cache_dim,
            dtype=self.store_dtype,
            device=self.data_ptrs.device,
            packed_fp8=False,
            scales=None,
        )
        return (
            DevicePoolInfo(
                pool_name=PoolName.KV,
                indices_from_pool=PoolName.KV,
                layer_ids=self.model_layer_ids,
                buffer_info=info,
            ),
        )

    def get_contiguous_buf_infos(self):
        """PD registration: one entry, the raw arena, addressed as
        ``raw_ptr + physical_page_id * page_bytes``. The layers interleave in
        each slot's entry, so the transfer item is a whole page envelope and both
        sides must build the pool with identical specs."""
        raw = self._arena.raw
        return [raw.data_ptr()], [self._arena.accessible_bytes], [self.page_bytes]


class LayerMajorMLAView(MLAView):
    """Per layer, a paged ``(pages, page_size, 1, row_bytes)`` view of a
    layer-major sub-pool's ``fp8_ds_mla`` latent rows, pages a unit apart, read
    from the sub-pool's unit layout; written quantized and read only by the
    dequantizing kernels. Pages also hold the unit's other parts, so transfers
    move whole units."""

    def __init__(
        self,
        *,
        arena: "KVArena",
        sub_pool: str,
        layout: UnitLayout,
        geometry,
        model_layer_ids: Tuple[int, ...],
    ):
        reason = latent_rows_refusal(geometry, layer_major=True)
        if reason is not None:
            raise ValueError(reason)
        row_format = geometry.row_format
        self.storage_rank_replicated = rank_replicated(layout)
        self._arena = arena
        self._sub_pool_name = sub_pool
        page_size = layout.page_size
        rows = layout.rows(part=KV_PART, family="kv")
        self.num_pages = band_units(arena, name=sub_pool)
        check_physical_id_bound(sub_pool=sub_pool, n_rows=self.num_pages * page_size)
        self.kv_buffer = [
            rows_view(
                raw=arena.raw,
                layout=layout,
                rows=rows,
                layer=layer,
                pages=self.num_pages,
                dtype=torch.uint8,
            )
            for layer in model_layer_ids
        ]
        self.page_bytes = layout.page_bytes
        self.size = self.num_pages * page_size - page_size
        self.page_size = page_size
        self.dtype = geometry.kv_cache_dtype
        self.store_dtype = torch.uint8
        self.device = arena.device
        self.kv_lora_rank = geometry.kv_lora_rank
        self.qk_rope_head_dim = geometry.qk_rope_head_dim
        # The stored row, in store dtype elements.
        self.kv_cache_dim = geometry.row_bytes() // self.store_dtype.itemsize
        self.layer_num = len(self.kv_buffer)
        self.start_layer = 0
        self.end_layer = self.layer_num - 1
        self.model_layer_ids = tuple(model_layer_ids)
        self.layer_transfer_counter = None
        self.data_ptrs = torch.tensor(
            [x.data_ptr() for x in self.kv_buffer],
            dtype=torch.uint64,
            device=self.device,
        )
        self.dsa_kv_cache_store_fp8 = True
        self.kv_scale_ue8m0 = row_format.scale_ue8m0
        self.quant_block_size = 128

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError(
            "block-quantized latent rows have no value slice; read them "
            "through the kernels that dequantize them"
        )

    def get_mla_kv_buffer(self, *args, **kwargs):
        raise NotImplementedError(
            "layer-major latent rows are read by page; gather them through the "
            "paged kernels"
        )

    def set_kv_buffer(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "layer-major latent rows are written through set_mla_kv_buffer"
        )

    def set_mla_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ) -> None:
        from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
            quantize_k_cache_separate,
        )

        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_write_loc(loc_info, loc, "set_mla_kv_buffer (layer-major MLA)")
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        nope, rope = quantize_k_cache_separate(
            cache_k_nope, cache_k_rope, scale_ue8m0=self.kv_scale_ue8m0
        )
        set_mla_kv_buffer_triton(self.kv_buffer[layer_id], loc, nope, rope)

    # -- whole units --

    def get_device_pool_infos(self):
        raise NotImplementedError(
            "a layer-major page is moved whole: use its page envelope"
        )


class DraftMLAView(MLAView):
    """Latent views of a draft runner's lanes, read from the rows its draft
    part (``part``) holds in the host's units; the host owns their
    allocation and IO."""

    def __init__(self, *, arena, sub_pool, layout, part: PartDecl, layer_lanes):
        geometry = part.geometry
        reason = latent_rows_refusal(geometry, layer_major=False)
        if reason is not None:
            raise ValueError(reason)
        self.token_replicas = part.token_replicas
        layer_ids = sorted(layer_lanes)
        assert layer_ids == list(range(len(layer_ids)))
        lanes = [layer_lanes[i] for i in layer_ids]
        assert len(set(lanes)) == len(lanes)
        self._arena = arena
        self._sub_pool_name = sub_pool
        self.layer_lanes = dict(layer_lanes)
        self.value_width = layout.rows(
            part=KV_PART, family="kv", owner=part.owner
        ).value_width
        self.kv_buffer = layer_rows(
            arena,
            sub_pool=sub_pool,
            layout=layout,
            family="kv",
            layer_ids=lanes,
            owner=part.owner,
        )
        page_size = layout.page_size
        self.page_size = page_size
        self.size = self.kv_buffer[0].shape[0] - page_size
        self.num_pages = (self.size + page_size) // page_size
        self.page_bytes = (
            page_size
            * layout.rows(part=KV_PART, family="kv", owner=part.owner).row_stride
        )
        self.dtype = geometry.kv_cache_dtype
        self.store_dtype = store_dtype_for(geometry.kv_cache_dtype)
        self.device = arena.device
        self.kv_lora_rank = geometry.kv_lora_rank
        self.qk_rope_head_dim = geometry.qk_rope_head_dim
        self.kv_cache_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.head_num = 1
        self.head_dim = self.kv_cache_dim
        self.layer_num = len(lanes)
        self.start_layer = 0
        self.end_layer = self.layer_num - 1
        self.model_layer_ids = tuple(layer_ids)
        self.layer_transfer_counter = None
        self.data_ptrs = torch.tensor(
            [x.data_ptr() for x in self.kv_buffer],
            dtype=torch.uint64,
            device=self.device,
        )


class MLAHostLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Latent host rows, including the physical page width under DCP."""

    buffer_info: MLABufferInfo
    capacity: int
    start_layer: int
    end_layer: int
    write_back_staging: object = None

    @property
    def device_layer_num(self) -> int:
        return self.buffer_info.device_layer_num

    def build(self, options: HostPoolOptions, *, draft_buffer_infos=()):
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
        from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout

        info = self.buffer_info
        page_layout = None
        if options.layout == "page_unified":
            page_layout = PageUnifiedLayout(
                page_size=options.page_size // options.dcp_size,
                layer_num=self.device_layer_num + len(draft_buffer_infos),
                head_num=1,
                head_group_num=1,
                head_dim=info.kv_cache_dim,
                itemsize=info.dtype.itemsize,
                is_mla=True,
            )
        return MLATokenToKVPoolHost(
            info,
            options.ratio,
            options.size,
            options.page_size,
            options.layout,
            pin_memory=options.pin_memory,
            allocator_type=options.allocator_type,
            pool_label=options.pool_label,
            device_capacity_tokens=self.capacity,
            start_layer=self.start_layer,
            end_layer=self.end_layer,
            target_layer_num=self.device_layer_num,
            override_kv_cache_dim=info.kv_cache_dim,
            draft_buffer_infos=draft_buffer_infos,
            write_back_staging=self.write_back_staging,
            page_unified_layout=page_layout,
            dcp_size=options.dcp_size,
            dcp_rank=options.dcp_rank,
            io_backend=options.io_backend,
        )
