"""The MLA layout: one latent row per layer in a token-major entry, and the
typed view that reads and stores it over a band of a `KVArena`."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.kvcache.mla_buffer import (
    get_mla_kv_buffer_triton,
    set_mla_kv_buffer_triton,
)
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.decl import MHAGeometry, MLAGeometry
from sglang.srt.mem_cache.kv.layout.base import (
    HostPoolOptions,
    SubPoolSpec,
    _check_row_alignment,
    check_physical_id_bound,
    dense_rows,
)
from sglang.srt.mem_cache.kv.memory.views import MLAKVView
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.layout.token_major import (
    DenseEntryLayout,
    DensePart,
    align_entry_bytes,
    align_part_offset,
    build_dense_views,
    draft_rows,
    draft_rows_bytes,
    replicated_token_layout,
    store_dtype_for,
)
from sglang.srt.mem_cache.memory_pool import (
    _prefix_valid_mla_write_loc,
    unwrap_write_loc,
    write_loc_is_physical,
)
from sglang.srt.platforms import current_platform
from sglang.srt.utils.async_probe import maybe_detect_oob

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import LayerDoneCounter
    from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo
    from sglang.srt.mem_cache.kv.memory.arena import KVArena


@dataclass(frozen=True, kw_only=True)
class MLASubPoolSpec(SubPoolSpec):
    """Per-slot layout of one MLA-shaped sub-pool.

    One latent row (``kv_lora_rank + qk_rope_head_dim``) per token per layer; V
    is a prefix slice of the same row, so there is no separate V region. Not a
    subclass of ``MHASubPoolSpec`` — the K+V byte math and the ``v_head_dim > 0``
    invariant there do not apply. With `draft_part` set, the draft's K and V
    parts follow the latent rows inside every slot's entry, as on an MHA host.
    """

    zero_units_on_handout: ClassVar[bool] = True

    kv_lora_rank: int
    qk_rope_head_dim: int
    store_dtype: torch.dtype

    def __post_init__(self):
        super().__post_init__()
        assert self.kv_lora_rank > 0, (
            f"kv_lora_rank must be positive; got {self.kv_lora_rank}"
        )
        assert self.qk_rope_head_dim > 0, (
            f"qk_rope_head_dim must be positive; got {self.qk_rope_head_dim}"
        )
        if self.draft_part is not None:
            assert isinstance(self.draft_part.geometry, (MHAGeometry, MLAGeometry)), (
                "dense entries carry dense draft K/V rows, never a state part"
            )
            if self.draft_part.index_geometry is not None:
                raise ValueError(
                    f"sub-pool {self.name!r}: a fused sparse draft with index keys "
                    "requires a composite sub-pool"
                )

    @property
    def kv_cache_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    def row_bytes(self) -> int:
        return self.kv_cache_dim * self.store_dtype.itemsize

    def host_entry_bytes(self) -> int:
        """Host (target-only) bytes for one slot, before any draft parts."""
        return self.layer_num * self.row_bytes()

    def draft_offset_in_entry(self) -> int:
        """Byte offset of the fused draft parts inside one slot's entry."""
        assert self.draft_part is not None
        return align_part_offset(self.host_entry_bytes())

    def entry_bytes(self) -> int:
        if self.draft_part is not None and self.draft_part.token_replicas > 1:
            return replicated_token_layout(self._target_parts(), self.draft_part)[
                0
            ].entry_bytes
        if self.draft_part is None:
            return align_entry_bytes(self.host_entry_bytes())
        return align_entry_bytes(
            self.draft_offset_in_entry() + draft_rows_bytes(self.draft_part)
        )

    def _target_parts(self):
        _check_row_alignment(self.name, latent=self.row_bytes())
        parts = (
            DensePart(
                name="kv",
                offset_bytes=0,
                layer_stride_bytes=self.row_bytes(),
                layer_num=self.layer_num,
                row_shape=(1, self.kv_cache_dim),
                dtype=self.store_dtype,
            ),
        )
        return parts

    def layout(self) -> DenseEntryLayout:
        parts = self._target_parts()
        if self.draft_part is not None:
            if self.draft_part.token_replicas > 1:
                return replicated_token_layout(parts, self.draft_part)[0]
            parts += draft_rows(self.draft_part, self.draft_offset_in_entry())
        return DenseEntryLayout(entry_bytes=self.entry_bytes(), parts=parts)

    def views(self, arena) -> List[torch.Tensor]:
        """Per-layer latent views over this sub-pool's band of ``arena``,
        indexed by the physical token id."""
        rows = dense_rows(arena, self.name)
        check_physical_id_bound(sub_pool=self.name, n_rows=rows)
        return build_dense_views(
            arena.raw, layout=self.layout(), part_name="kv", num_slots=rows
        )

    def draft_views(self, arena) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Per-layer K and V views of the draft parts fused into this
        sub-pool's entries: the same rows, the same ids."""
        part = self.draft_part
        assert part is not None, f"sub-pool {self.name!r} carries no fused draft part"
        rows = dense_rows(arena, self.name)
        layout = (
            self.layout()
            if part.token_replicas == 1
            else replicated_token_layout(self._target_parts(), part)[1]
        )
        rows *= part.token_replicas
        return tuple(
            build_dense_views(arena.raw, layout=layout, part_name=part, num_slots=rows)
            for part in (
                ("draft_kv",)
                if isinstance(part.geometry, MLAGeometry)
                else ("draft_k", "draft_v")
            )
        )

    def get_dtype(self) -> torch.dtype:
        return self.store_dtype


class MLAView(MLAKVView):
    """One MLA sub-pool's per-layer latent rows over its band of a `KVArena`:
    ``(rows, 1, kv_lora_rank + qk_rope_head_dim)`` tensors whose slot stride is
    the whole entry, indexed by the physical token id. V is a prefix slice of the
    same row. The arena owns, moves and zeroes the bytes; writes take physical
    ids in this sub-pool's id space, already resolved under DCP by the write
    translation.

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
    cpu_copy_carries_mamba = False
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
    cpu_offloading_chunk_size = 8192

    def __init__(
        self,
        *,
        arena: "KVArena",
        spec: MLASubPoolSpec,
        kv_cache_dtype: torch.dtype,
        page_size: int,
        model_layer_ids: Optional[Tuple[int, ...]] = None,
    ):
        assert spec.store_dtype == store_dtype_for(kv_cache_dtype), (
            f"sub-pool {spec.name!r} store dtype {spec.store_dtype} does not "
            f"match kv cache dtype {kv_cache_dtype}"
        )
        self._init_view(
            arena=arena,
            spec=spec,
            kv_cache_dtype=kv_cache_dtype,
            store_dtype=spec.store_dtype,
            page_size=page_size,
            model_layer_ids=model_layer_ids,
        )

    def _init_view(
        self,
        *,
        arena: "KVArena",
        spec,
        kv_cache_dtype: torch.dtype,
        store_dtype: torch.dtype,
        page_size: int,
        model_layer_ids: Optional[Tuple[int, ...]],
    ) -> None:
        self._has_draft_parts = spec.draft_part is not None
        # An MLA latent is replicated, but a fused MHA draft carries rank-local heads.
        self.storage_rank_replicated = spec.draft_part is None or isinstance(
            spec.draft_part.geometry, MLAGeometry
        )
        self._arena = arena
        self._sub_pool_name = spec.name
        self.kv_buffer = spec.views(arena)
        self.num_pages = arena.extent_entries(spec.name) // page_size
        self.page_bytes = page_size * spec.entry_bytes()
        # Rows 0..page_size-1 are the padding sink; physical ids run to the rows.
        self.size = self.num_pages * page_size - page_size
        self.page_size = page_size
        self.dtype = kv_cache_dtype
        self.store_dtype = store_dtype
        self.device = arena.device
        self.kv_lora_rank = spec.kv_lora_rank
        self.qk_rope_head_dim = spec.qk_rope_head_dim
        self.kv_cache_dim = spec.kv_cache_dim
        self.layer_num = spec.layer_num
        # Addressed by the 0..N-1 index of its layers.
        self.start_layer = 0
        self.end_layer = spec.layer_num - 1
        self.model_layer_ids = (
            tuple(range(spec.layer_num)) if model_layer_ids is None else model_layer_ids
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
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id)
        return self._typed(self.kv_buffer[layer_id])

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id)
        return self._typed(self.kv_buffer[layer_id][..., : self.kv_lora_rank])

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
        kv_buffer = self.get_key_buffer(layer_id)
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
        buf = self.kv_buffer[layer_id]
        if buf.dim() == 4:
            buf[loc // self.page_size, loc % self.page_size] = cache_k
        else:
            buf[loc] = cache_k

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
        from sglang.srt.mem_cache.kv.layout.page import page_envelope_host_layout

        if self._has_draft_parts:
            return page_envelope_host_layout(
                self._arena,
                self._sub_pool_name,
                self.size
                if self.host_capacity_tokens is None
                else self.host_capacity_tokens,
                self.page_size,
            )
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

    # -- retraction copies, at physical ids --

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        current_platform.synchronize()
        kv_cache_cpu = []
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            kv_cache_cpu.append([])
            if self.kv_buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(indices), chunk_size):
                chunk = indices[i : i + chunk_size]
                kv_cache_cpu[-1].append(
                    self.kv_buffer[layer_id][chunk].to("cpu", non_blocking=True)
                )
        current_platform.synchronize()
        return kv_cache_cpu

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        current_platform.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            if self.kv_buffer[layer_id].shape[0] == 0:
                continue
            for i in range(0, len(indices), chunk_size):
                chunk = indices[i : i + chunk_size]
                kv_cpu = kv_cache_cpu[layer_id][i // chunk_size]
                assert kv_cpu.shape[0] == len(chunk)
                self.kv_buffer[layer_id][chunk] = kv_cpu.to(
                    self.kv_buffer[0].device, non_blocking=True
                )
        current_platform.synchronize()


class LayerMajorMLAView(MLAView):
    """Per layer, a paged ``(pages, page_size, 1, row_bytes)`` view of a
    composite sub-pool's ``fp8_ds_mla`` latent rows, pages a unit apart;
    written quantized and read only by the dequantizing kernels. Pages also
    hold the unit's other parts, so transfers move whole units."""

    def __init__(
        self,
        *,
        arena: "KVArena",
        spec,
        geometry,
        page_size: int,
        model_layer_ids: Tuple[int, ...],
    ):
        from sglang.srt.mem_cache.kv.decl import FP8_DS_MLA, KV_PART

        assert spec.page_size == page_size
        row_format = geometry.row_format
        if row_format is None or row_format.name != FP8_DS_MLA:
            raise ValueError(
                "layer-major latent rows are stored only in the "
                f"{FP8_DS_MLA!r} row format; got "
                f"{'plain rows' if row_format is None else repr(row_format.name)}"
            )
        self._has_draft_parts = False
        self.storage_rank_replicated = True
        self._arena = arena
        self._sub_pool_name = spec.name
        self.kv_buffer = spec.part_views(arena, KV_PART)
        self.num_pages = arena.extent_entries(spec.name) // page_size
        self.page_bytes = spec.page_bytes()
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

    def host_layout(self):
        from sglang.srt.mem_cache.kv.layout.page import page_envelope_host_layout

        return page_envelope_host_layout(
            self._arena,
            self._sub_pool_name,
            self.size
            if self.host_capacity_tokens is None
            else self.host_capacity_tokens,
            self.page_size,
        )

    def get_device_pool_infos(self):
        raise NotImplementedError(
            "a composite unit is moved whole: use its page envelope"
        )

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        raise NotImplementedError(
            "retraction backs a unified pool up by whole units in its arena"
        )

    def load_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError(
            "retraction backs a unified pool up by whole units in its arena"
        )


class RawLayerMajorMLAView(MLAView):
    """Per layer, a paged ``(pages, page_size, 1, kv_cache_dim)`` view of a
    composite sub-pool's raw latent rows, pages a unit apart; written in the
    cache dtype and read by row id (`SparseRowCache`) or paged kernels. Pages
    also hold the unit's other parts (such as index keys and optional fused
    draft parts), so transfers move whole units."""

    def __init__(
        self,
        *,
        arena: "KVArena",
        spec,
        geometry,
        page_size: int,
        model_layer_ids: Tuple[int, ...],
    ):
        from sglang.srt.mem_cache.kv.decl import KV_PART

        assert spec.page_size == page_size
        if geometry.row_format is not None:
            raise ValueError(
                "raw layer-major latent rows cannot carry a row_format; got "
                f"{geometry.row_format.name!r}"
            )
        store_dtype = store_dtype_for(geometry.kv_cache_dtype)
        self._has_draft_parts = spec.draft_part is not None
        self.storage_rank_replicated = spec.draft_part is None or isinstance(
            spec.draft_part.geometry, MLAGeometry
        )
        self._arena = arena
        self._sub_pool_name = spec.name
        self.kv_buffer = spec.typed_part_views(arena, KV_PART, store_dtype)
        self.num_pages = arena.extent_entries(spec.name) // page_size
        self.page_bytes = spec.page_bytes()
        self.size = self.num_pages * page_size - page_size
        self.page_size = page_size
        self.dtype = geometry.kv_cache_dtype
        self.store_dtype = store_dtype
        self.device = arena.device
        self.kv_lora_rank = geometry.kv_lora_rank
        self.qk_rope_head_dim = geometry.qk_rope_head_dim
        self.kv_cache_dim = geometry.kv_lora_rank + geometry.qk_rope_head_dim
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

    # -- whole units --

    def host_layout(self):
        from sglang.srt.mem_cache.kv.layout.page import page_envelope_host_layout

        return page_envelope_host_layout(
            self._arena,
            self._sub_pool_name,
            self.size
            if self.host_capacity_tokens is None
            else self.host_capacity_tokens,
            self.page_size,
        )

    def get_device_pool_infos(self):
        raise NotImplementedError(
            "a composite unit is moved whole: use its page envelope"
        )

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        raise NotImplementedError(
            "retraction backs a unified pool up by whole units in its arena"
        )

    def load_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError(
            "retraction backs a unified pool up by whole units in its arena"
        )


class DraftMLAView(MLAView):
    """Latent views of a draft's lanes; the host owns their allocation and IO."""

    def __init__(self, *, arena, host_spec, layer_lanes, page_size):
        part = host_spec.draft_part
        assert part is not None and isinstance(part.geometry, MLAGeometry)
        geometry = part.geometry
        self.token_replicas = part.token_replicas
        layer_ids = sorted(layer_lanes)
        assert layer_ids == list(range(len(layer_ids)))
        lanes = [layer_lanes[i] for i in layer_ids]
        assert len(set(lanes)) == len(lanes)
        assert all(0 <= lane < part.lane_num for lane in lanes)
        (views,) = host_spec.draft_views(arena)
        self._has_draft_parts = True
        self._arena = arena
        self._sub_pool_name = host_spec.name
        self.layer_lanes = dict(layer_lanes)
        self.kv_buffer = [views[lane] for lane in lanes]
        self.page_size = page_size
        buf0 = self.kv_buffer[0]
        total_slots = (
            buf0.shape[0] * buf0.shape[1] if buf0.dim() == 4 else buf0.shape[0]
        )
        self.size = total_slots - page_size
        self.num_pages = total_slots // page_size
        self.page_bytes = page_size * host_spec.entry_bytes() // part.token_replicas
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
        target_layer_num = len(info.layer_indices)
        page_layout = None
        if options.layout == "page_unified":
            page_layout = PageUnifiedLayout(
                page_size=options.page_size // options.dcp_size,
                layer_num=target_layer_num + len(draft_buffer_infos),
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
            target_layer_num=target_layer_num,
            override_kv_cache_dim=info.kv_cache_dim,
            draft_buffer_infos=draft_buffer_infos,
            write_back_staging=self.write_back_staging,
            page_unified_layout=page_layout,
            dcp_size=options.dcp_size,
            dcp_rank=options.dcp_rank,
            io_backend=options.io_backend,
        )
