"""NPU-only KV pool variant for DeepSeek-V4.

The full/SWA/C4/C128 KV buffers keep their Ascend-specific PA_ND layout. The
Compressor state buffers, however, use the same ownership and flat ``state_loc``
rules as the GPU implementation:

* C4A/C4Li state follows SWA physical pages.
* C128A state follows ``req_pool_idx`` and absolute position.

``NPUCompressStatePool`` adds the contiguous 3-D view and positive dummy
location required by the Atlas fused compressor operators; the V4 compressor
op consumes the explicit cache_mode=2 table on every arch. V4.1's ratio-2
pending-pair pool keeps the plain GPU-style class and is addressed through
the cycle request-bank ABI instead. There is no paged state allocator or
``cache_mode=1`` compatibility storage.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch_npu
from sgl_kernel_npu.operators.mem_cache import (
    kv_compress_epilog,
    kv_compress_epilog_v2,
)

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
    get_a3_c2_state_bank_count,
    use_dsv41_mqsmla_kv_layout,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.mem_cache.deepseek_v4_buffer_info import (
    DSV4IndexerBufferInfo,
    DSV4PagedBufferInfo,
)
from sglang.srt.mem_cache.deepseek_v4_compress_state import CompressStatePool
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    ONLINE_C128,
    DeepSeekV4IndexerPool,
    DeepSeekV4SingleKVPool,
    DeepSeekV4TokenToKVPool,
)
from sglang.srt.runtime_context import get_schedule


class NPUDeepSeekV4SingleKVPool(DeepSeekV4SingleKVPool):
    """NPU PA_ND variant of the full / SWA / c4 / c128 single-KV pool.

    The sparse-attention ops read KV in PA_ND layout
    ``(num_pages, kernel_page_size, num_kv_heads=1, dim)``, with ``dim`` packing
    K_nope + K_rope as bf16 before arch35 and as packed FP8 rows on arch35 (see
    :class:`NPUDSV4KVLayout`). C4 uses its native page so its physical page id
    can be shared with the corresponding full page. C128 uses its independently
    configured physical page size; Full/SWA use the global page size.
    """

    def __init__(
        self,
        *args,
        layout: NPUDSV4KVLayout,
        kernel_page_size: int,
        **kwargs,
    ):
        # Set before super().__init__: it calls _create_buffers() ->
        # create_buffer(), which reads self.layout and self.kernel_page_size.
        self.layout = layout
        self.kernel_page_size = kernel_page_size
        # The CUDA base __init__ has no kernel_page_size parameter.
        super().__init__(*args, **kwargs)

    def paged_buffer_info(self) -> DSV4PagedBufferInfo:
        if self.store_dtype != torch.bfloat16:
            return super().paged_buffer_info()
        return DSV4PagedBufferInfo.from_buffers(
            self.kv_buffer, page_slots=self.kernel_page_size, layout="pa_nd"
        )

    @property
    def dsv4_arch35_packed_kv_dim(self) -> int:
        # V4 on arch35 (upstream ABI): resolve the row width through the layout
        # so the runtime-owned encoding has one definition.
        return NPUDSV4KVLayout.V4_FP8.kv_info(
            self.qk_nope_head_dim, self.qk_rope_head_dim
        )[0]

    def create_buffer(self, *, num_pages: int):
        # Non-bf16 store dtype (shouldn't happen here) falls back to base layout.
        if self.store_dtype != torch.bfloat16:
            return super().create_buffer(num_pages=num_pages)
        kv_dim, kv_dtype = self.layout.kv_info(
            self.qk_nope_head_dim, self.qk_rope_head_dim
        )
        self.kv_cache_total_dim = kv_dim
        # The HiCache assembler uses bytes_per_page_padded as host item_bytes.
        self.bytes_per_page_padded = self.kernel_page_size * kv_dim * kv_dtype.itemsize
        # Writes are flat-indexed by loc; kernel_page_size is the physical page
        # layout the NPU operators see.
        npu_num_pages = (self.size + self.kernel_page_size + 1) // self.kernel_page_size
        return torch.zeros(
            npu_num_pages,
            self.kernel_page_size,
            1,
            kv_dim,
            dtype=kv_dtype,
            device=self.device,
        )


def _write_dsv41_bf16_rows(buf, loc, cache):
    """Fixed-shape A3 scatter; page zero is reserved for padding, never live KV."""
    rows = buf.view(-1, 1, buf.shape[-1])
    slots = loc.reshape(-1).long()
    values = cache.reshape(-1, 1, buf.shape[-1]).to(rows.dtype)
    if values.shape[0] != slots.shape[0]:
        raise ValueError("DeepSeek-V4.1 cache write requires one slot per token")
    # Keep replay shapes fixed. Duplicate padding writers all store zero.
    valid = slots > 0
    values = torch.where(valid[:, None, None], values, 0)
    rows.index_copy_(0, slots.clamp_min(0), values)


class DSV41NPUSingleKVPool(NPUDeepSeekV4SingleKVPool):
    """NPU DeepSeek-V4.1 KV pool.

    A3 stores unquantized BF16 rows. A5 rows are fully quantized with no bf16
    RoPE tail, so the row width and store dtype come from
    :class:`NPUDSV4KVLayout`. ``V41_SWA_FP8`` is the model-wide window/main
    pool (FP8 E4M3 + UE8M0 scales, 528 B, written by
    ``_write_dsv41_e8m0_kv``) and ``V41_CMP_FP4`` one ratio's compressed pool
    (FP4 E2M1 + E4M3 scales, 288 B, written by the vendored FlashMLA store;
    whose page holds ``page_size // ratio`` rows so its page id lines up with
    the full page id). The ratio-1 compressed pool keeps the global page size
    like the window pool but still takes the compressed row format, pre-tagged
    through ``DSV4NPUTokenToKVPool.compressed_kv_layout()``.
    """

    def __init__(
        self,
        *args,
        layout: NPUDSV4KVLayout,
        kernel_page_size: int,
        **kwargs,
    ):
        assert layout in (
            NPUDSV4KVLayout.V41_BF16,
            NPUDSV4KVLayout.V41_SWA_FP8,
            NPUDSV4KVLayout.V41_CMP_FP4,
            NPUDSV4KVLayout.V41_MQSMLA_SWA_FP8,
            NPUDSV4KVLayout.V41_MQSMLA_CMP_FP4,
        ), layout
        super().__init__(
            *args, layout=layout, kernel_page_size=kernel_page_size, **kwargs
        )

    @property
    def dsv41_row_bytes(self) -> int:
        _, dtype = self.layout.kv_info(self.qk_nope_head_dim, self.qk_rope_head_dim)
        return self.kv_cache_total_dim * dtype.itemsize

    def create_buffer(self, *, num_pages: int):
        kv_dim, kv_dtype = self.layout.kv_info(
            self.qk_nope_head_dim, self.qk_rope_head_dim
        )
        self.kv_cache_total_dim = kv_dim
        # The HiCache assembler uses bytes_per_page_padded as host item_bytes.
        self.bytes_per_page_padded = self.kernel_page_size * kv_dim * kv_dtype.itemsize
        npu_num_pages = (self.size + self.kernel_page_size + 1) // self.kernel_page_size
        return torch.zeros(
            npu_num_pages,
            self.kernel_page_size,
            1,
            kv_dim,
            dtype=kv_dtype,
            device=self.device,
        )


class NPUCompressStatePool(CompressStatePool):
    """Thin Atlas adapter over the shared GPU-style ring state pool.

    Allocation, sizing, ring ownership and address translation are inherited from
    :class:`CompressStatePool`. NPU requests a contiguous 3-D view, enforces the
    FP32 state-cache contract and replaces invalid locations with a cleared row:
    location 0 is valid in explicit mode, and the fused compressor kernels
    consume unsigned offsets.
    """

    def __init__(
        self,
        *,
        size: int,
        overlap: bool,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
        enable_memory_saver: bool,
        ratio: int,
        ring_size: int,
        request_scoped: bool,
        swa_page_size: int,
    ):
        assert ratio in (
            4,
            128,
        ), f"NPUCompressStatePool only supports ratio in (4, 128); got {ratio}"
        assert dtype == torch.float32, (
            "arch22 npu.compressor requires FP32 state_cache, "
            f"but NPUCompressStatePool got {dtype}."
        )
        assert ring_size > 0, f"ring_size must be positive, got {ring_size}"
        super().__init__(
            size=size,
            ring_size=ring_size,
            overlap=overlap,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            enable_memory_saver=enable_memory_saver,
            ratio=ratio,
            online=False,
            request_scoped=request_scoped,
            swa_page_size=swa_page_size,
            state_cache_page_size=ring_size,
        )
        self.dummy_state_loc = self._size - 1

        # The shared pool initializes its dummy row. A cold C128 request bank
        # additionally needs every row initialized before its first partial use.
        if ratio == 128:
            self.kv_score_buffer.clear()

    def _replace_invalid_with_dummy(self, state_loc: torch.Tensor) -> torch.Tensor:
        return torch.where(
            state_loc < 0,
            torch.full_like(state_loc, self.dummy_state_loc),
            state_loc,
        )

    def translate_from_swa_loc_to_state_loc(
        self, swa_loc: torch.Tensor
    ) -> torch.Tensor:
        return self._replace_invalid_with_dummy(
            super().translate_from_swa_loc_to_state_loc(swa_loc)
        )

    def translate_from_req_position_to_state_loc(
        self, req_pool_indices: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return self._replace_invalid_with_dummy(
            super().translate_from_req_position_to_state_loc(
                req_pool_indices, positions
            )
        )


class NPUDeepSeekV4IndexerPool(DeepSeekV4IndexerPool):
    """NPU c4-indexer pool. Allocates only the dedicated int8 K + float16 scale
    buffers in PA_ND layout at the native C4 ``kernel_page_size``, written by
    ``torch_npu.npu_scatter_nd_update_`` and read by
    ``cann_ops_transformer.quant_lightning_indexer`` (DSV4; the backend calls it
    through the ``sgl_kernel_npu.operators.indexer`` wrapper). DSV4.1's low-ratio
    pools override the row format and are read by the ds41 ops instead. The base
    packed CUDA ``index_k_with_scale_buffer`` stays None: every NPU consumer
    reads the buffers here directly.
    """

    def __init__(self, *args, kernel_page_size: int, **kwargs):
        # Set before super().__init__, which calls _create_buffer().
        self._kernel_page_size = kernel_page_size
        super().__init__(*args, **kwargs)

    def _create_buffer(self):
        # The packed CUDA buffer is unused on NPU; keep the attribute for the
        # generic ``is not None`` checks.
        self.index_k_with_scale_buffer = None
        kp = self._kernel_page_size
        npu_num_pages = (self.size + kp + 1) // kp
        (
            k_dim,
            scale_dim,
            index_k_dtype,
            index_scale_dtype,
        ) = self._npu_index_row_dims()
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.index_k_buffer = [
                torch.zeros(
                    npu_num_pages,
                    kp,
                    1,
                    k_dim,
                    dtype=index_k_dtype,
                    device=self.device,
                )
                for _ in range(self.layer_num)
            ]
            self.index_scale_buffer = [
                torch.zeros(
                    npu_num_pages,
                    kp,
                    1,
                    scale_dim,
                    dtype=index_scale_dtype,
                    device=self.device,
                )
                for _ in range(self.layer_num)
            ]

    def _npu_index_row_dims(self) -> Tuple[int, int, torch.dtype, torch.dtype]:
        """Last-dim sizes and dtypes of the NPU index K / scale PA_ND buffers.

        The c4 (fp8) pool stores ``index_head_dim`` fp8 values plus a single
        fp32 scale per token. The V4.1 low-ratio pools override this to store
        packed fp4 with one uint8 scale per 32 values (see
        :class:`DSV41NPUIndexerPool`).
        """
        layout = NPUDSV4KVLayout.V4_FP8 if is_npu_arch35() else NPUDSV4KVLayout.V4_BF16
        return layout.indexer_kv_info(self.index_head_dim)

    def indexer_buffer_info(self) -> DSV4IndexerBufferInfo:
        return DSV4IndexerBufferInfo(
            key=DSV4PagedBufferInfo.from_buffers(
                self.index_k_buffer,
                page_slots=self._kernel_page_size,
                layout="pa_nd",
            ),
            scale=DSV4PagedBufferInfo.from_buffers(
                self.index_scale_buffer,
                page_slots=self._kernel_page_size,
                layout="pa_nd",
            )
            # A3 V4.1 BF16 index K has no scale payload to transfer.
            if self.index_scale_buffer[0].numel()
            else None,
        )

    @property
    def has_npu_storage(self) -> bool:
        return True

    def get_index_k(self, layer_id: int) -> torch.Tensor:
        return self.index_k_buffer[layer_id]

    def get_index_scale(self, layer_id: int) -> torch.Tensor:
        return self.index_scale_buffer[layer_id]

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError(
            "NPU indexer pools keep key and scale in separate PA_ND buffers; "
            "use get_index_k / get_index_scale instead"
        )

    def contiguous_page_row_buffers(self) -> List[torch.Tensor]:
        # NPU analogue of the base fp4 branch: expose the PA_ND K and scale
        # buffers as 2D uint8 page-row views for generic row consumers.
        return [
            buf.view(torch.uint8).flatten(1)
            for buf in (*self.index_k_buffer, *self.index_scale_buffer)
        ]

    def set_index_k_scale(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: Optional[torch.Tensor],
    ) -> None:
        d = self.index_head_dim
        loc_long = loc.view(-1, 1).long()
        index_k_cache = self.index_k_buffer[layer_id]
        torch_npu.npu_scatter_nd_update_(
            index_k_cache.view(-1, 1, d),
            loc_long,
            index_k.to(index_k_cache.dtype).view(-1, 1, d),
        )
        if index_k_scale is not None:
            index_scale_cache = self.index_scale_buffer[layer_id]
            torch_npu.npu_scatter_nd_update_(
                index_scale_cache.view(-1, 1, 1),
                loc_long,
                index_k_scale.to(index_scale_cache.dtype).view(-1, 1, 1),
            )


class DSV41NPUIndexerPool(NPUDeepSeekV4IndexerPool):
    """NPU DeepSeek-V4.1 index K: BF16 on A3, packed FP4 on A5.

    ``indexer_prologue_k_dsl`` consumes two separate PA_ND buffers::

        k_cache        uint8 [pages, page_size // ratio, 1, index_head_dim // 2]
        k_scale_cache  uint8 [pages, page_size // ratio, 1, index_head_dim // 32]

    which is 64 + 4 = 68 bytes per token at ``index_head_dim == 128``, matching
    ``get_dsv4_indexer_bytes_per_token(..., use_fp4_indexer=True)``. The inherited
    fp8-shaped buffers are replaced through :meth:`_npu_index_row_dims`.

    K is written by the operator itself (its ``cache_index`` is an INT64 loc whose
    ``-1`` entries are skipped), so the inherited torch scatter
    :meth:`set_index_k_scale` is not used.
    """

    def __init__(self, *args, kernel_page_size: int, **kwargs):
        super().__init__(*args, kernel_page_size=kernel_page_size, **kwargs)

    def _npu_index_row_dims(self) -> Tuple[int, int, torch.dtype, torch.dtype]:
        assert self.index_head_dim > 0, self.index_head_dim
        layout = (
            NPUDSV4KVLayout.V41_CMP_FP4 if is_npu_arch35() else NPUDSV4KVLayout.V41_BF16
        )
        return layout.indexer_kv_info(self.index_head_dim)

    def contiguous_page_row_buffers(self) -> List[torch.Tensor]:
        if is_npu_arch35():
            return super().contiguous_page_row_buffers()
        return [buf.view(torch.uint8).flatten(1) for buf in self.index_k_buffer]

    def set_index_k_scale(self, layer_id, loc, index_k, index_k_scale):
        if is_npu_arch35():
            return super().set_index_k_scale(layer_id, loc, index_k, index_k_scale)
        assert index_k_scale is None, "A3 V4.1 index K is unquantized BF16"
        _write_dsv41_bf16_rows(self.index_k_buffer[layer_id], loc, index_k)


class DSV4NPUTokenToKVPool(DeepSeekV4TokenToKVPool):
    """NPU-only DSV4 KV pool with explicit-location ring state buffers.

    The full / SWA / c4 / c128 KV pools use the NPU PA_ND layout
    (:class:`NPUDeepSeekV4SingleKVPool`), :class:`NPUCompressStatePool` exposes
    the explicit-location ring view required by arch22, and the indexer pool adds
    dedicated int8 K + fp16 scale buffers (:class:`NPUDeepSeekV4IndexerPool`). The
    generic-accessor / port-hook methods below stand in for the CUDA store-cache
    chain, which the community base leaves as ``NotImplementedError``.
    """

    def __init__(
        self,
        *args,
        npu_window_generation: Optional[str] = None,
        **kwargs,
    ):
        c128_page_size = get_schedule().c128_page_size
        if c128_page_size <= 0 or c128_page_size % 16 != 0:
            raise ValueError(
                "c128_page_size must be a positive multiple of 16 for the NPU "
                f"sparse-attention operator, got {c128_page_size}"
            )
        self.c128_page_size = c128_page_size
        # Pin the row generation instead of inferring it from
        # ``compression_ratios``: a draft worker's builder empties that list but
        # its rows must stay V4.
        if npu_window_generation not in (None, "v4", "v41"):
            raise ValueError(
                "npu_window_generation must be None, 'v4' or 'v41', got "
                f"{npu_window_generation!r}"
            )
        self._npu_window_generation = npu_window_generation
        self._v41_mqsmla_kv = use_dsv41_mqsmla_kv_layout()
        # The shared base sets this only for a draft ring; default it so the
        # SWA sink selection can tell a ring from a paged pool.
        self.swa_req_ring_size = None
        super().__init__(*args, **kwargs)

    def _is_v41_model(self) -> bool:
        pinned = getattr(self, "_npu_window_generation", None)
        if pinned is not None:
            return pinned == "v41"
        return any(
            r in NPUDSV4KVLayout.COMPRESSED_RATIOS for r in self.compression_ratios
        )

    def compressed_kv_layout(self, compress_ratio: int):
        """V4.1 low ratios use the compressed format of the window reader."""
        if compress_ratio in NPUDSV4KVLayout.COMPRESSED_RATIOS and self._is_v41_model():
            if self._window_kv_layout().is_mqsmla:
                return NPUDSV4KVLayout.V41_MQSMLA_CMP_FP4
            return (
                NPUDSV4KVLayout.V41_CMP_FP4
                if is_npu_arch35()
                else NPUDSV4KVLayout.V41_BF16
            )
        return NPUDSV4KVLayout.V4_FP8 if is_npu_arch35() else NPUDSV4KVLayout.V4_BF16

    def _npu_layout_tag(self, layout: NPUDSV4KVLayout) -> str:
        """One pd_kv_layout piece: layout value plus the concrete row bytes."""
        row_dim, dtype = layout.kv_info(self.qk_nope_head_dim, self.qk_rope_head_dim)
        return f"{layout.value}:{row_dim * dtype.itemsize}B"

    def pd_kv_layout(self) -> str:
        """NPU row contract for PD peers: generation plus row bytes.

        The shared enum values collide across NPU generations and quant
        revisions (both V4 and V4.1 report a ``v4``-family main tag, and the
        A5 rows changed byte width with the FlashMLA cutover: win 528 B,
        cmp 288 B), so each pool side is tagged with its layout value and
        byte width instead.
        """
        if self.uniform_fp8:
            return super().pd_kv_layout()
        compressed = [
            f"c{ratio}:{self._npu_layout_tag(self.compressed_kv_layout(ratio))}"
            for ratio in sorted(set(self.compression_ratios) - {0})
        ]
        return ",".join(
            [self._npu_layout_tag(self._window_kv_layout()), *compressed]
        )

    @property
    def v41_uses_mqsmla(self) -> bool:
        return self._window_kv_layout().is_mqsmla

    def _window_kv_layout(self):
        """Row format of the non-compressed (full/swa/window) pools.

        A draft worker stays on the V4 row format: its forward runs the V4
        sparse-attention op even when the target is V4.1. ``_build_dsv4_kv_pool``
        pins that through ``npu_window_generation``.
        """
        if self._is_v41_model():
            if not is_npu_arch35():
                return NPUDSV4KVLayout.V41_BF16
            if self._v41_mqsmla_kv:
                return NPUDSV4KVLayout.V41_MQSMLA_SWA_FP8
            return NPUDSV4KVLayout.V41_SWA_FP8
        return NPUDSV4KVLayout.V4_FP8 if is_npu_arch35() else NPUDSV4KVLayout.V4_BF16

    def _build_request_window(
        self,
        *,
        layers: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        enable_memory_saver: bool,
        draft_tokens: int,
    ):
        """Use shared window metadata with NPU row storage and A3 address mapping."""
        from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import (
            NPURequestWindowMemory,
            dsv41_request_window_spec,
        )
        from sglang.srt.mem_cache.dsv41_request_window import (
            request_window_workspace_rows,
        )

        layout = self._window_kv_layout()
        row_dim, row_dtype = layout.kv_info(
            self.qk_nope_head_dim, self.qk_rope_head_dim
        )
        spec = dsv41_request_window_spec(
            num_slots=self.num_req_slots,
            layers=layers,
            page_size=page_size,
            capacity=self.sliding_window + draft_tokens,
            workspace_rows=request_window_workspace_rows(
                self.num_req_slots, self.sliding_window, draft_tokens
            ),
            row_dim=row_dim,
            row_dtype=row_dtype,
        )
        memory = NPURequestWindowMemory(
            spec,
            device=torch.device(device),
            enable_memory_saver=enable_memory_saver,
        )
        return memory.view, memory

    def _make_kv_pool(
        self,
        *,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        global_page_size: int,
        cls: type = DeepSeekV4SingleKVPool,
        kv_layout: NPUDSV4KVLayout,
    ) -> NPUDeepSeekV4SingleKVPool:
        # NPU does not use the HiSparse c4 device pool; fail loud if someone
        # enables it so the silent layout mismatch surfaces at init.
        assert cls is DeepSeekV4SingleKVPool, (
            "enable_hisparse is not supported on the NPU DSV4 KV pool "
            f"(got c4 pool class {cls.__name__})."
        )
        pool_args = (
            size,
            page_size,
            dtype,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
        )
        # Every pool arrives pre-tagged by _window_kv_layout() or
        # compressed_kv_layout(); a raw shared value here is a caller bug.
        assert isinstance(kv_layout, NPUDSV4KVLayout), (
            f"NPU pools require an NPUDSV4KVLayout, got {kv_layout!r}"
        )
        if kv_layout in (
            NPUDSV4KVLayout.V41_BF16,
            NPUDSV4KVLayout.V41_SWA_FP8,
            NPUDSV4KVLayout.V41_CMP_FP4,
            NPUDSV4KVLayout.V41_MQSMLA_SWA_FP8,
            NPUDSV4KVLayout.V41_MQSMLA_CMP_FP4,
        ):
            # A V4.1 window page is the global page; a compressed page
            # holds global // ratio rows. Both keep their own page as
            # the kernel view.
            return DSV41NPUSingleKVPool(
                *pool_args,
                layout=kv_layout,
                kernel_page_size=page_size,
            )
        # A V4 window page is the global page; c4 keeps its native page and
        # c128 its independently configured page.
        if page_size * 4 == global_page_size:
            kernel_page_size = page_size
        elif page_size * 128 == global_page_size:
            kernel_page_size = self.c128_page_size
        else:
            kernel_page_size = global_page_size
        return NPUDeepSeekV4SingleKVPool(
            *pool_args,
            layout=kv_layout,
            kernel_page_size=kernel_page_size,
        )

    def _get_state_pool(self, layer_id: int, from_indexer: bool) -> CompressStatePool:
        """Select this layer's attention vs c4-indexer compress-state pool.
        Wraps the community getters so the NPU port hooks below don't index the
        pool lists directly."""
        if from_indexer:
            return self.get_indexer_compress_states(layer_id)
        return self.get_attention_compress_states(layer_id)

    def _make_compress_state_pool(
        self, ratio: int, *, head_dim: int, enable_memory_saver: bool
    ) -> NPUCompressStatePool:
        # ONLINE_C128 (CUDA-only) collapses the c128 ring to size 1; the NPU fused
        # compressor has no online mode, so assert the config mismatch early.
        assert not (ratio == 128 and ONLINE_C128), (
            "SGLANG_OPT_USE_ONLINE_COMPRESS is incompatible with the "
            "NPU fused compressor (no online mode in the kernel)."
        )
        config = self.compressed_pool_configs[ratio]
        ring_size = self.get_ring_size(ratio)
        # cache_mode=2 addresses one ring bank per request. V4's compressor
        # op (upstream ABI) reaches the request-scoped c128 banks through the
        # explicit table's req-position translation, and V4.1's ds41
        # compressor through the cycle request-bank table. Both need enough
        # physical banks for every req_pool_idx.
        size = config.state_size
        return NPUCompressStatePool(
            size=size,
            ring_size=ring_size,
            overlap=ratio == 4,
            head_dim=head_dim,
            dtype=config.state_dtype,
            device=self.device,
            enable_memory_saver=enable_memory_saver,
            ratio=ratio,
            request_scoped=ratio == 128,
            swa_page_size=self.swa_page_size,
        )

    def _make_pair_state_pool(self, enable_memory_saver: bool) -> CompressStatePool:
        """Ratio-2 pending-pair state exposed as a physical
        ``[block_num, ring_size, 2*D]`` bank.

        The community factory leaves the flat ``page_size=1`` default, on which
        :attr:`CompressStatePool.state_cache_3d` raises. That view is the
        ``state_cache`` the fused ``ds41.compressor`` gets on arch35, with one
        request bank per ``state_block_table`` row. A3 also needs physical
        capacity for TP-padded batches.
        """
        ring_size = self.get_ring_size(2)
        num_req_slots = self.num_req_slots
        if not is_npu_arch35():
            num_req_slots = get_a3_c2_state_bank_count(num_req_slots)
        return CompressStatePool(
            size=num_req_slots * ring_size,
            ring_size=ring_size,
            overlap=False,
            head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
            dtype=torch.float32,
            device=self.device,
            enable_memory_saver=enable_memory_saver,
            ratio=2,
            request_scoped=True,
            online=False,
            state_cache_page_size=ring_size,
        )

    def _make_indexer_pool(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        index_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        force_fp4: bool = False,
        global_page_size: Optional[int] = None,
        index_k_page8: bool = False,
    ) -> NPUDeepSeekV4IndexerPool:
        assert not index_k_page8, (
            "index_k_page8 is a CUDA/AITER fp4 layout; the NPU pool expresses "
            "the same packing through indexer_prologue_k_dsl's combined_block_size."
        )
        is_v41 = self._is_v41_model()
        if force_fp4:
            assert is_v41, (
                "force_fp4 indexer pools on NPU are the DeepSeek-V4.1 low-ratio "
                f"pools, but compression_ratios={list(self.compression_ratios)}"
            )
            # Ratios 1 and 2 share the same packed-fp4 row shape, told apart
            # only by ``size``, so the pool needs no ratio-derived state.
            pool = DSV41NPUIndexerPool(
                size,
                page_size,
                dtype,
                index_head_dim,
                layer_num,
                device,
                enable_memory_saver,
                kernel_page_size=page_size,
                use_fp4_indexer=is_npu_arch35(),
                global_page_size=global_page_size,
            )
            # Same fp4 reference-rounding marker the base sets for `force_fp4`
            # pools; index_k_page8 is CUDA/AITER-only and stays False here.
            pool.index_k_rne = is_npu_arch35()
            return pool
        # Indexer shares C4 addresses and therefore uses the same native page.
        return NPUDeepSeekV4IndexerPool(
            size,
            page_size,
            dtype,
            index_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            kernel_page_size=page_size,
            global_page_size=global_page_size,
        )

    def get_contiguous_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """Main PD buffers addressed by the full KV page id.

        One item is the whole content of one full page: a C4 / low-ratio
        compressed pool pages at ``page_size // ratio`` rows, i.e. exactly the
        rows one full page holds, which is why the two share a page id. The
        index pools page at ``DSV41_INDEX_PAGE_SIZE`` instead, so one item is
        the run of index pages tiling a full page.
        """
        data_ptrs: List[int] = []
        data_lens: List[int] = []
        item_lens: List[int] = []

        if self.c4_kv_pool is not None:
            indexer_pool = self._indexer_pool(4)
            for buf in (
                self.c4_kv_pool.kv_buffer
                + indexer_pool.index_k_buffer
                + indexer_pool.index_scale_buffer
            ):
                data_ptrs.append(buf.data_ptr())
                data_lens.append(buf.nbytes)
                item_lens.append(buf[0].nbytes)

        # V4.1 has no C4 pool: its main component is the per-ratio compressed
        # KV + index K + index scale. Both PD peers walk the V4.1 low ratios
        # against the same compression config, so entries pair up positionally;
        # pools without such layers contribute nothing.
        for ratio in NPUDSV4KVLayout.COMPRESSED_RATIOS:
            kv_pool = self.kv_pools.get(ratio)
            if kv_pool is None:
                continue
            for buf in kv_pool.kv_buffer:
                data_ptrs.append(buf.data_ptr())
                data_lens.append(buf.nbytes)
                item_lens.append(buf[0].nbytes)
            indexer_pool = self._indexer_pool(ratio)
            slots_per_full_page = self.page_size // ratio
            assert slots_per_full_page % indexer_pool.page_size == 0, (
                f"ratio-{ratio} index pages of {indexer_pool.page_size} slots do "
                f"not tile a full page of {slots_per_full_page} slots"
            )
            index_pages_per_full_page = slots_per_full_page // indexer_pool.page_size
            for buf in (
                *indexer_pool.index_k_buffer,
                *indexer_pool.index_scale_buffer,
            ):
                if not buf.numel():
                    continue  # A3 BF16 index K has no scale payload to transfer.
                data_ptrs.append(buf.data_ptr())
                data_lens.append(buf.nbytes)
                item_lens.append(buf[0].nbytes * index_pages_per_full_page)

        return data_ptrs, data_lens, item_lens

    def get_state_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """SWA KV, C4 attention state, then C4 indexer state, all SWA-page indexed."""
        if self.request_window is not None:
            # Export the persistent request rings; attention stages their rows
            # through the shared workspace.
            window = self.request_window
            data_ptrs: List[int] = []
            data_lens: List[int] = []
            item_lens: List[int] = []
            for layer in range(window.state.shape[0]):
                buf = window.state[layer]
                data_ptrs.append(buf.data_ptr())
                data_lens.append(buf.nbytes)
                item_lens.append(buf[0].nbytes * window.page_size)
        else:
            buffers = self.swa_kv_pool.kv_buffer
            data_ptrs = [buf.data_ptr() for buf in buffers]
            data_lens = [buf.nbytes for buf in buffers]
            item_lens = [buf[0].nbytes for buf in buffers]

        for pools in (self.compress_state_pools, self.indexer_compress_state_pools):
            for pool in pools:
                if pool is None or pool.ratio != 4:
                    continue
                state = pool.kv_score_buffer.kv_score
                data_ptrs.append(state.data_ptr())
                data_lens.append(state.nbytes)
                item_lens.append(state[0].nbytes * pool.ring_size)

        return data_ptrs, data_lens, item_lens

    def get_c128_kv_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        if self.c128_kv_pool is None:
            # DeepSeek-V4.1 has no ratio-128 compression.
            return [], [], []
        buffers = self.c128_kv_pool.kv_buffer
        return (
            [buf.data_ptr() for buf in buffers],
            [buf.nbytes for buf in buffers],
            [buf[0].nbytes for buf in buffers],
        )

    def get_kv_layer_ids(self) -> List[int]:
        """Global layer id per main PD buffer, in registration order."""
        if self.c4_kv_pool is None:
            return []
        c4_ids = self.sources_by_ratio.get(4, [])
        indexer_pool = self._indexer_pool(4)
        ids: List[int] = []
        for buffers in (
            self.c4_kv_pool.kv_buffer,
            indexer_pool.index_k_buffer,
            indexer_pool.index_scale_buffer,
        ):
            ids.extend(layer_id for _, layer_id in zip(buffers, c4_ids))
        return ids

    def get_c128_layer_ids(self) -> List[int]:
        if self.c128_kv_pool is None:
            return []
        return list(self.sources_by_ratio.get(128, []))

    def get_swa_state_layer_ids(self) -> List[int]:
        """Global layer ids in ``get_state_buf_infos`` registration order."""
        ids = self.swa_layer_ids()
        for pools in (self.compress_state_pools, self.indexer_compress_state_pools):
            ids.extend(
                layer_id
                for layer_id, pool in enumerate(pools)
                if pool is not None and pool.ratio == 4
            )
        return ids

    def get_state_cache(self, layer_id: int, from_indexer: bool) -> torch.Tensor:
        """FP32 ``[block_num, ring_size, 2*coff*D]`` view of this layer's
        kv+score buffer, i.e. the compressor operator's ``state_cache``
        argument."""
        return self._get_state_pool(layer_id, from_indexer).state_cache_3d

    # ------------------------------------------------------------------
    # Generic KV accessors (community base raises NotImplementedError; CUDA uses
    # store_cache). AscendAttnBackend reads KV through these, routed to the right
    # sub-pool by compression ratio.
    # ------------------------------------------------------------------

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        self.wait_layer_transfer(layer_id)
        item = self.layer_mapping[layer_id]
        ratio = item.compress_ratio
        if ratio == 0:
            return self.swa_kv_pool.kv_buffer[self._swa_local_layer_id(layer_id)]
        if ratio == 4:
            return self.c4_kv_pool.kv_buffer[item.compress_layer_id]
        if ratio == 128:
            return self.c128_kv_pool.kv_buffer[item.compress_layer_id]
        raise ValueError(f"unsupported compress_ratio={ratio} for get_key_buffer")

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        # V4 uses MQA / latent attention, so K doubles as V.
        return self.get_key_buffer(layer_id)

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        buf = self.get_key_buffer(layer_id)
        return buf, buf

    def get_swa_buffer(
        self, layer_id: int, loc: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return the SWA layer's KV cache in PA_ND layout
        (num_pages, page_size, num_kv_heads=1, dim). When ``loc`` is given,
        flatten across (num_pages, page_size) and gather the matching tokens,
        so the shape becomes (num_tokens, 1, dim).
        """
        if self.request_window is not None:
            window = self.request_window
            local = self._swa_local_layer_id(layer_id)
            kv = window.buffer(local)
            if loc is not None:
                return kv[loc.to(torch.int64)].unsqueeze(1)
            return kv.view(-1, window.page_size, 1, kv.shape[-1])
        self.wait_layer_transfer(layer_id)
        # Index by PP-stage-local layer_id, not compress_layer_id (a per-bucket
        # counter that would collide across ratios). swa_kv_pool is sized
        # layer_num=stage_layer_num (only this PP stage's layers).
        kv = self.swa_kv_pool.kv_buffer[self._swa_local_layer_id(layer_id)]
        if loc is not None:
            kv = kv.flatten(0, 1)[loc]
        return kv

    def get_index_k(self, layer_id: int) -> torch.Tensor:
        """The layer's indexer-K payload buffer (PA_ND, packed fp4/fp8).

        ``DSV41NPUIndexerPool`` keeps K and its scales in two separate buffers
        per ratio, so they are reached through the layer's *ratio* index pool
        rather than through the token-to-KV pool itself.
        """
        self.wait_layer_transfer(layer_id)
        item = self.layer_mapping[layer_id]
        return self._indexer_pool(item.compress_ratio).get_index_k(
            item.compress_layer_id
        )

    def get_index_scale(self, layer_id: int) -> torch.Tensor:
        """The layer's indexer-K scale buffer (one uint8 E8M0 per 32 values)."""
        self.wait_layer_transfer(layer_id)
        item = self.layer_mapping[layer_id]
        return self._indexer_pool(item.compress_ratio).get_index_scale(
            item.compress_layer_id
        )

    def get_compress_buffer(
        self,
        layer_id: int,
        from_indexer: bool = False,
        loc: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Return the compressed KV buffer for a c4 / c128 layer.

        Routes to c4 / c128 kv_pool by layer compression ratio. Returns
        ``None`` for ratio == 0 (no compress KV exists). The
        from_indexer=True branch returns the dedicated quantized K buffer that
        ``cann_ops_transformer.quant_lightning_indexer`` consumes.
        """
        self.wait_layer_transfer(layer_id)
        item = self.layer_mapping[layer_id]
        if item.compress_ratio == 0:
            return None
        if from_indexer:
            indexer_pool = self._indexer_pool(item.compress_ratio)
            kv = indexer_pool.get_index_k(item.compress_layer_id)
        else:
            compress_pool = item.compress_kv_pool
            assert compress_pool is not None, "Missing compressed KV pool"
            kv = compress_pool.kv_buffer[item.compress_layer_id]
        if loc is not None:
            kv = kv.flatten(0, 1)[loc]
        return kv

    @staticmethod
    def _dead_rows_to_sink(
        cache: torch.Tensor, loc: torch.Tensor, sink: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map -1 rows to ``sink`` and zero their payload, without a host sync."""
        dead = loc < 0
        loc = torch.where(dead, loc.new_full((), sink), loc)
        rows = dead.reshape(-1, *([1] * (cache.dim() - 1)))
        return torch.where(rows, cache.new_zeros(()), cache), loc

    def set_swa_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache: torch.Tensor,
        *,
        all_valid: bool = False,
    ) -> None:
        """Write SWA rows at flat token locations.
        Use all_valid when every cache row already has a valid slot."""
        if self.request_window is not None:
            window = self.request_window
            local = self._swa_local_layer_id(layer_id)
            if cache.ndim == 3:
                cache = cache.squeeze(1)
            if all_valid and loc.numel() != cache.shape[0]:
                all_valid = False
            # MLP-sync padding can extend the model's KV rows past the
            # layout's valid slots; park those rows on the sink.
            if not all_valid:
                if loc.numel() < cache.shape[0]:
                    loc = torch.cat(
                        [
                            loc.reshape(-1),
                            torch.full(
                                (cache.shape[0] - loc.numel(),),
                                -1,
                                dtype=loc.dtype,
                                device=loc.device,
                            ),
                        ]
                    )
                elif loc.numel() > cache.shape[0]:
                    raise ValueError(
                        "request-window SWA write has more slots than KV rows: "
                        f"{loc.numel()} > {cache.shape[0]}"
                    )
            buf = window.buffer(local)
            # Eager and graph layouts both park dead rows on the workspace tail.
            sink = buf.shape[0] - 1
            if not all_valid:
                cache, loc = self._dead_rows_to_sink(cache, loc, sink)
            layout = self._window_kv_layout()
            if layout is NPUDSV4KVLayout.V41_SWA_FP8 or layout.is_mqsmla:
                self._write_dsv41_packed_kv(
                    buf=buf, loc=loc, cache=cache, layout=layout
                )
            else:
                buf[loc.to(torch.int64)] = cache.to(buf.dtype)
            return
        # Index by PP-stage-local layer_id (see get_swa_buffer).
        pool = self.swa_kv_pool
        if self.swa_req_ring_size is not None:
            cache, loc = self._dead_rows_to_sink(cache, loc, pool.size)
        buf = pool.kv_buffer[self._swa_local_layer_id(layer_id)]
        if isinstance(pool, DSV41NPUSingleKVPool):
            if not is_npu_arch35():
                _write_dsv41_bf16_rows(buf, loc, cache)
                return
            # A V4.1 window row is FP8 E4M3 + UE8M0 scales (528 B), not the V4
            # 584-byte arch35 row: the attention kernels read ori_kv with all
            # head_dim values quantized and one ue8m0 scale byte per 32.
            self._write_dsv41_packed_kv(
                buf=buf, loc=loc, cache=cache, layout=pool.layout
            )
            return
        if pool.layout is NPUDSV4KVLayout.V4_FP8:
            self._write_arch35_packed_kv(buf=buf, loc=loc, cache=cache)
            return
        buf_flat = buf.flatten(0, 1)  # (num_pages * page_size, 1, dim)
        # Caller (V4 MQALayer) may hand us cache shaped (T, dim); the buffer has
        # an explicit num_kv_heads=1 axis, so insert it.
        if cache.ndim == buf_flat.ndim - 1:
            cache = cache.unsqueeze(1)
        buf_flat[loc] = cache.to(buf_flat.dtype)

    def _write_arch35_packed_kv(
        self,
        *,
        buf: torch.Tensor,
        loc: torch.Tensor,
        cache: torch.Tensor,
    ) -> None:
        cache_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        if cache.shape[-1] != cache_dim:
            raise RuntimeError(
                f"DSV4 Ascend 950 KV cache expects input last dim {cache_dim}, "
                f"got shape={tuple(cache.shape)}."
            )
        cache_2d = cache.reshape(-1, cache_dim).to(torch.bfloat16).contiguous()
        slot_mapping = loc.reshape(-1).contiguous()
        if cache_2d.shape[0] != slot_mapping.shape[0]:
            raise RuntimeError(
                "DSV4 Ascend 950 KV cache write expects one slot per token, got "
                f"{cache_2d.shape[0]} rows and {slot_mapping.shape[0]} slots."
            )
        if cache_2d.shape[0] == 0:
            return
        kv_compress_epilog(
            buf,
            cache_2d,
            slot_mapping,
        )

    def _write_dsv41_packed_kv(
        self,
        *,
        buf: torch.Tensor,
        loc: torch.Tensor,
        cache: torch.Tensor,
        layout: NPUDSV4KVLayout,
    ) -> None:
        """Quantize ``cache`` (bf16, last dim ``qk_nope + qk_rope``) into a V4.1
        pool row at flat token positions ``loc``.

        Every head_dim value is quantized (no bf16 RoPE tail, unlike the V4
        ``_write_arch35_packed_kv``), so RoPE must already be applied by the
        caller. Both A5 sides have native writers: window/``ori_kv`` is
        ``_write_dsv41_e8m0_kv`` (528 B), compressed/``cmp_kv`` is the vendored
        FlashMLA store kernel (288 B).
        """
        cache_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        if cache.shape[-1] != cache_dim:
            raise RuntimeError(
                f"DeepSeek-V4.1 KV cache expects input last dim {cache_dim}, "
                f"got shape={tuple(cache.shape)}."
            )
        cache_2d = cache.reshape(-1, cache_dim).to(torch.bfloat16).contiguous()
        slot_mapping = loc.reshape(-1).contiguous()
        if cache_2d.shape[0] != slot_mapping.shape[0]:
            raise RuntimeError(
                "DeepSeek-V4.1 KV cache write expects one slot per token, got "
                f"{cache_2d.shape[0]} rows and {slot_mapping.shape[0]} slots."
            )
        if cache_2d.shape[0] == 0:
            return
        if layout.is_mqsmla:
            quant_mode, quant_group_size = layout.quant
            kv_compress_epilog_v2(
                buf.view(-1, buf.shape[-1]),
                cache_2d,
                slot_mapping,
                quant_group_size=quant_group_size,
                quant_mode=quant_mode,
                round_scale=True,
                x_scale=1.0,
            )
            return
        if layout is NPUDSV4KVLayout.V41_SWA_FP8:
            self._write_dsv41_e8m0_kv(
                buf=buf, cache_2d=cache_2d, slot_mapping=slot_mapping
            )
            return
        if layout is NPUDSV4KVLayout.V41_CMP_FP4:
            self._write_dsv41_fp4_kv(
                buf=buf, cache_2d=cache_2d, slot_mapping=slot_mapping
            )
            return
        assert layout is NPUDSV4KVLayout.V41_BF16, layout

    def _write_dsv41_fp4_kv(
        self,
        *,
        buf: torch.Tensor,
        cache_2d: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Quantize bf16 rows into the 288-byte fp4+e4m3 compressed row.

        The vendored DeepInfer store kernel quantizes each group of 16 values
        with an E4M3 scale (amax/6 semantics), writing the FP4 payload and the
        32 scale bytes in one kernel; the FlashMLA attention kernels consume
        these bytes directly. -1 slots are skipped by the kernel.
        """
        from sglang.srt.hardware_backend.npu.dsv4.dsv41_flashmla_kv import (
            store_flashmla_kv,
        )

        store_flashmla_kv(cache_2d, buf, slot_mapping)

    def _write_dsv41_e8m0_kv(
        self,
        *,
        buf: torch.Tensor,
        cache_2d: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Quantize bf16 rows into the 528-byte ue8m0 window row.

        The released MXFP8 writer emits 16-bit scale words (544 B rows); the
        fused ``v41f_qkv_lora`` kernel writes one ue8m0 byte per group instead.
        Reuse the validated writer into a scratch 544-byte row, then compact the
        16 scale words to their exponent bytes and scatter the 528-byte rows.
        """
        rows = cache_2d.shape[0]
        scratch = torch.empty(
            (rows, 544), dtype=torch.float8_e4m3fn, device=cache_2d.device
        )
        # ``slot_mapping`` addresses the whole pool, so it cannot index the
        # rows-sized scratch. Pack rows densely with a local mapping, then
        # scatter the compacted rows to their real slots.
        slots = slot_mapping.reshape(-1).to(torch.int64)
        valid = slots >= 0
        local = torch.where(
            valid,
            torch.arange(rows, dtype=slots.dtype, device=slots.device),
            torch.full_like(slots, -1),
        )
        kv_compress_epilog_v2(
            scratch,
            cache_2d,
            local,
            quant_group_size=32,
            quant_mode="mxfp8_bf16",
            round_scale=True,
            x_scale=1.0,
        )
        raw = scratch.view(torch.uint8)
        words = raw[:, 512:544].contiguous().view(torch.uint16)
        exponents = (words.to(torch.int32) >> 7).to(torch.uint8)
        compact = torch.cat((raw[:, :512], exponents), dim=1)
        flat = buf.view(torch.uint8).view(-1, buf.shape[-1])
        # Boolean-indexed scatter lowers to aclnnNonzeroV2, which faults on
        # aicore in the prefill-sized batch. Park invalid rows on the last
        # (sink) row and use index_copy_ so no nonzero is emitted.
        sink = flat.shape[0] - 1
        safe_slots = torch.where(
            valid, slots, torch.full_like(slots, sink)
        ).clamp_(0, sink)
        flat.index_copy_(0, safe_slots, compact)

    def set_swa_key_buffer_radix_fused_norm_rope(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        kv: torch.Tensor,
        kv_weight: torch.Tensor,
        eps: float,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        kv_out = torch_npu.npu_rms_norm(kv, kv_weight, eps)[0]

        rope_dim = freqs_cis.shape[-1] * 2

        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

        cos, sin = Dsv4NpuRoPE.for_freqs(freqs_cis).get_cos_sin(
            positions,
            kv_out.dtype,
            view_4d=True,
            allow_build=True,
            cache_dtype=torch.float32,
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            kv_out.reshape(kv_out.shape[0], -1, kv_out.shape[-1]),
            None,
            cos,
            sin,
            qk_nope_dim=kv_out.shape[-1] - rope_dim,
        )

        # Window and draft-ring stores resolve dead rows to their own sinks.
        if self.request_window is None and self.swa_req_ring_size is None:
            swa_loc = swa_loc.clamp_min(0)
        self.set_swa_buffer(
            layer_id,
            swa_loc.to(torch.int64),
            kv_out,
        )

    def set_compress_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        kv: torch.Tensor,
        kv_scale: Optional[torch.Tensor],
        from_indexer: bool,
    ) -> None:
        # Routes to the indexer pool (from_indexer) or to the compressed KV pool
        # of this layer's ratio (4 / 128, plus 1 / 2 for DeepSeek-V4.1). NPU
        # bypasses CUDA fused_store_cache with direct writes into the PA_ND rows.
        item = self.layer_mapping[layer_id]
        ratio = item.compress_ratio
        compress_layer_id = item.compress_layer_id
        device_type = kv.device.type
        if from_indexer:
            indexer_pool = self._indexer_pool(ratio)
            if isinstance(indexer_pool, DSV41NPUIndexerPool) and not is_npu_arch35():
                indexer_pool.set_index_k_scale(compress_layer_id, loc, kv, kv_scale)
                return
            if device_type == "npu":
                assert indexer_pool.has_npu_storage, (
                    "NPU index buffers not allocated; pool was init'd on CUDA?"
                )
                indexer_pool.set_index_k_scale(compress_layer_id, loc, kv, kv_scale)
                return
            if kv_scale is None:
                indexer_pool.set_index_fused(compress_layer_id, loc, kv)
                return
            indexer_pool.set_index_k_scale_buffer(compress_layer_id, loc, kv, kv_scale)
            return
        compress_pool = item.compress_kv_pool
        assert compress_pool is not None, "Missing compressed KV pool"
        if isinstance(compress_pool, DSV41NPUSingleKVPool) and not is_npu_arch35():
            assert kv_scale is None, "A3 V4.1 compressed KV is unquantized BF16"
            _write_dsv41_bf16_rows(compress_pool.kv_buffer[compress_layer_id], loc, kv)
            return
        if device_type == "npu":
            # PA_ND layout: kv_buffer[layer_id] shape = (num_pages, page_size,
            # 1, kv_dim). Flatten (num_pages, page_size) and index by `loc`.
            buf = compress_pool.kv_buffer[compress_layer_id]
            if isinstance(compress_pool, DSV41NPUSingleKVPool):
                # DeepSeek-V4.1 compressed KV: a bf16 latent goes in and a
                # fully-quantized row comes out, so no separate scale tensor.
                assert kv_scale is None, (
                    "the DeepSeek-V4.1 compressed KV is quantized by "
                    "kv_compress_epilog_v2 from a bf16 latent, not from a "
                    "separate scale tensor"
                )
                self._write_dsv41_packed_kv(
                    buf=buf, loc=loc, cache=kv, layout=compress_pool.layout
                )
                return
            if compress_pool.layout is NPUDSV4KVLayout.V4_FP8:
                self._write_arch35_packed_kv(buf=buf, loc=loc, cache=kv)
                return
            buf_flat = buf.flatten(0, 1)
            kv_view = kv.to(buf_flat.dtype)
            if kv_view.ndim == buf_flat.ndim - 1:
                kv_view = kv_view.unsqueeze(1)
            buf_flat[loc] = kv_view
            return
        compress_pool.set_key_buffer_fused(compress_layer_id, loc, kv)

    def get_compress_dequant_scale_buffer(
        self,
        layer_id: int,
        from_indexer: bool,
    ) -> torch.Tensor:
        # The indexer scale is fp16 on pre-Ascend 950 parts and fp32 on Ascend 950.
        assert from_indexer, "only indexer compress pool has dequant scale"
        item = self.layer_mapping[layer_id]
        indexer_pool = self._indexer_pool(item.compress_ratio)
        return indexer_pool.get_index_scale(item.compress_layer_id)
