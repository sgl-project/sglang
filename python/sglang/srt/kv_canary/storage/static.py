"""The canary's storage on static KV pools: one side buffer of label rows per
band, beside the pool."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.kv_canary.verify import RealKvSource
from sglang.kernels.ops.kvcache.physical_ids import AddressSource
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import (
    alloc_canary_buf,
    make_paged_source,
    make_row_source,
    resolve_real_kv_read_bytes,
)
from sglang.srt.kv_canary.pool_patcher.cpu_copy import patch_label_copy
from sglang.srt.kv_canary.storage.api import (
    CanaryBand,
    CanaryCarriage,
    PoolKind,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.memory.views import MHAKVView, MLAKVView
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    KVCache,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MHATokenToKVPoolMXFP8,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

logger = logging.getLogger(__name__)

# Match top-level static pools exactly. A hybrid linear pool exposes only
# its attention layers to the canary.
_SERVED_POOLS: tuple[type, ...] = (
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MHATokenToKVPoolMXFP8,
    MLATokenToKVPool,
    DSATokenToKVPool,
    SWAKVPool,
    HybridLinearKVPool,
    DeepSeekV4TokenToKVPool,
)


class StaticCanaryStorage:
    """A static pool's bands: one per token sub-pool its layer router lists
    with a layer in it, each with a label buffer of its own. A window
    sub-pool's band translates token ids through the pool's full-to-window
    table. MHA and MLA sub-pools differ only in the rows a band fingerprints."""

    def __init__(
        self, *, bands: tuple[CanaryBand, ...], carriage: CanaryCarriage
    ) -> None:
        self._bands = bands
        self._carriage = carriage

    def bands(self) -> tuple[CanaryBand, ...]:
        return self._bands

    def carriage(self) -> CanaryCarriage:
        return self._carriage

    @staticmethod
    def serves(pool: KVCache) -> bool:
        return type(pool) in _SERVED_POOLS

    @staticmethod
    def carriage_of(pool: KVCache) -> CanaryCarriage:
        """Describe how labels can travel for a served pool.

        PD can send the labels as separate state components if the pool and
        layout support KV transfer. DeepSeek-V4 only labels its window and
        has no such transfer. CPU retraction also needs a compatible chunk
        format and a copy of every per-slot buffer the reader needs.
        """
        if isinstance(pool, DeepSeekV4TokenToKVPool):
            return CanaryCarriage(pd=False, retraction=False)
        return CanaryCarriage(pd=True, retraction=_retraction_carried(pool))

    @classmethod
    def attach(
        cls,
        *,
        pool: KVCache,
        config: CanaryConfig,
        device: torch.device,
        kv_token_id_vs_position_offset: int,
    ) -> StaticCanaryStorage:
        """Allocate labels and wrap CPU copies when the pool supports retraction.
        ``kv_token_id_vs_position_offset`` goes into every
        band (0 for a target pool; 1 for a draft pool, whose input-ids rotation
        shifts the slot-to-token mapping by one)."""
        if not cls.serves(pool):
            raise NotImplementedError(
                f"kv-canary: no label storage for pool class {type(pool).__name__}; "
                f"served: {sorted(c.__name__ for c in _SERVED_POOLS)}"
            )
        carriage = cls.carriage_of(pool)
        read_bytes = resolve_real_kv_read_bytes(config)
        if isinstance(pool, DeepSeekV4TokenToKVPool):
            bands = (
                _dsv4_window_band(
                    pool,
                    device=device,
                    kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
                ),
            )
        else:
            router = pool.layer_router
            bands = tuple(
                _band(
                    pool,
                    sub_pool=sub_pool.name,
                    view=router.view(sub_pool.name),
                    device=device,
                    read_bytes=read_bytes,
                    fold_v=config.fold_v_into_fingerprint,
                    kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
                )
                for sub_pool in router.sub_pools()
                # A window-only EAGLE step routes no layers to the full pool.
                if sub_pool.layer_ids
            )
            # Build every band before changing any copy method. A window restore
            # filters each sub-pool's own chunks, including its label rows.
            if carriage.retraction:
                for band in bands:
                    assert band.sub_pool is not None
                    patch_label_copy(
                        router.view(band.sub_pool), label_buffers=(band.labels,)
                    )
        logger.info(
            "kv-canary static storage: pool=%s read_bytes=%d bands=%s "
            "sources=%s kv_token_id_vs_position_offset=%d carriage=%s",
            type(pool).__name__,
            read_bytes,
            [band.kind.name for band in bands],
            # Per band, each source's segments x bytes read per segment.
            [
                [
                    f"{s.num_segments}x{s.read_bytes_per_segment}"
                    for s in band.real_kv_sources
                ]
                for band in bands
            ],
            kv_token_id_vs_position_offset,
            carriage,
        )
        return cls(bands=bands, carriage=carriage)


def _band(
    pool: KVCache,
    *,
    sub_pool: str,
    view: object,
    device: torch.device,
    read_bytes: int,
    fold_v: bool,
    kv_token_id_vs_position_offset: int,
) -> CanaryBand:
    window = sub_pool == IdSpaceKind.SLIDING_WINDOW
    num_slots, sources = _slots_and_sources(
        pool, sub_pool=sub_pool, view=view, read_bytes=read_bytes, fold_v=fold_v
    )
    return CanaryBand(
        kind=PoolKind.SWA if window else PoolKind.FULL,
        labels=alloc_canary_buf(num_slots=num_slots, device=device),
        real_kv_sources=sources,
        addresses=AddressSource.for_static(
            num_slots,
            view.page_size,
            swa_map=pool.full_to_swa_index_mapping if window else None,
        ),
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
        sub_pool=sub_pool,
    )


def _slots_and_sources(
    pool: KVCache, *, sub_pool: str, view: object, read_bytes: int, fold_v: bool
) -> tuple[int, tuple[RealKvSource, ...]]:
    """A view's slot count and the bytes its labels fingerprint: the first
    layer's K (and V when folded) of an MHA view, the first layer's latent rows
    of an MLA view, and a DSA view's index keys too."""
    if not isinstance(view, (MHAKVView, MLAKVView)):
        raise NotImplementedError(
            f"kv-canary: sub-pool {sub_pool!r} of {type(pool).__name__} keeps its rows "
            f"in a {type(view).__name__}; labels cover MHA and MLA rows only"
        )
    # The pool's slots: an HND or vectorized_5d buffer's leading dim counts pages.
    num_slots = view.size + view.page_size
    if isinstance(view, MHAKVView):
        return num_slots, _mha_sources(view, read_bytes=read_bytes, fold_v=fold_v)
    if read_bytes == 0:
        return num_slots, ()
    sources = make_row_source(
        layer_buffer=_first_kept_layer(view.kv_buffer), read_bytes=read_bytes
    )
    if isinstance(view, DSATokenToKVPool):
        sources += _index_key_source(view, read_bytes=read_bytes)
    return num_slots, sources


def _mha_sources(
    view: MHAKVView, *, read_bytes: int, fold_v: bool
) -> tuple[RealKvSource, ...]:
    """The first layer's K, and V when folded, in the pool's layout: a row
    per slot (NHD), one segment per head (HND), or a 16-byte segment per head
    and chunk (vectorized_5d; K only)."""
    layout = view.kv_cache_layout
    if layout not in ("nhd", "hnd", "vectorized_5d"):
        raise NotImplementedError(
            f"kv-canary: no label sources for the {layout} layout"
        )
    if read_bytes == 0:
        return ()
    k_buffer, v_buffer = view.k_buffer[0], view.v_buffer[0]
    if layout == "nhd":
        sources = make_row_source(layer_buffer=k_buffer, read_bytes=read_bytes)
        if fold_v:
            sources += make_row_source(layer_buffer=v_buffer, read_bytes=read_bytes)
        return sources
    if layout == "hnd":
        sources = _head_segments(
            k_buffer, page_size=view.page_size, read_bytes=read_bytes
        )
        if fold_v:
            sources += _head_segments(
                v_buffer, page_size=view.page_size, read_bytes=read_bytes
            )
        return sources

    # Each 16-byte vectorized V chunk holds elements of several tokens.
    if fold_v:
        raise NotImplementedError(
            "kv-canary: the vectorized_5d layout's V rows cannot be fingerprinted"
        )
    return _chunk_segments(k_buffer, page_size=view.page_size, read_bytes=read_bytes)


def _head_segments(
    buffer: torch.Tensor, *, page_size: int, read_bytes: int
) -> tuple[RealKvSource, ...]:
    """An HND buffer ``[pages, heads, page_size, head_dim]``: a slot's row is
    one segment per head, a page's rows of one head apart."""
    if buffer.dim() != 4 or buffer.shape[2] != page_size:
        raise NotImplementedError(
            f"kv-canary: an hnd pool's buffer {tuple(buffer.shape)} is not "
            f"[pages, heads, {page_size}, head_dim]"
        )
    _, heads, _, head_dim = buffer.shape
    head_bytes = head_dim * buffer.element_size()
    return make_paged_source(
        buffer=buffer,
        page_size=page_size,
        token_stride_bytes=head_bytes,
        read_bytes=read_bytes,
        num_segments=heads,
        segment_stride_bytes=page_size * head_bytes,
    )


def _chunk_segments(
    buffer: torch.Tensor, *, page_size: int, read_bytes: int
) -> tuple[RealKvSource, ...]:
    """A vectorized_5d K buffer ``[pages, heads, head_dim // x, page_size, x]``,
    ``x`` elements a 16-byte chunk: a slot's row is one chunk per head and
    chunk index, in row order."""
    if (
        buffer.dim() != 5
        or buffer.shape[3] != page_size
        or buffer.shape[4] * buffer.element_size() != 16
    ):
        raise NotImplementedError(
            f"kv-canary: a vectorized_5d pool's {buffer.dtype} K buffer "
            f"{tuple(buffer.shape)} is not [pages, heads, head_dim // x, {page_size}, x] "
            "with 16-byte rows of x"
        )
    _, heads, chunks, _, x = buffer.shape
    chunk_bytes = x * buffer.element_size()
    return make_paged_source(
        buffer=buffer,
        page_size=page_size,
        token_stride_bytes=chunk_bytes,
        read_bytes=read_bytes,
        num_segments=heads * chunks,
        segment_stride_bytes=page_size * chunk_bytes,
    )


def _index_key_source(
    pool: DSATokenToKVPool, *, read_bytes: int
) -> tuple[RealKvSource, ...]:
    """Read one index key per slot, excluding the scales at the end of each page."""
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )

    # Pooled keys span tokens. Replicated DCP packs several [keys][scales]
    # pages into a single buffer row, so a token stride would cross scales.
    if pool.index_page_size != pool.page_size:
        raise NotImplementedError(
            "kv-canary: DSA index keys require one key per slot and one index "
            f"page per KV page (index_kpool={pool.index_kpool}, "
            f"index_page_size={pool.index_page_size}, page_size={pool.page_size})"
        )
    if pool.index_k_fp4 or aiter_can_use_preshuffle_paged_mqa():
        raise NotImplementedError(
            "kv-canary: DSA index keys must be token-major, not HIP FP4 or "
            "AITER preshuffled"
        )
    # Layers reusing top-k keep no local index keys. Their latent KV still
    # contributes to the fingerprint when the entire sub-pool reuses top-k.
    if all(pool.skip_topk_layers):
        return ()
    return make_paged_source(
        buffer=_first_kept_layer(pool.index_key_cache.buffer),
        page_size=pool.page_size,
        token_stride_bytes=pool.index_key_bytes_per_token,
        read_bytes=read_bytes,
    )


def _first_kept_layer(buffers: list[torch.Tensor]) -> torch.Tensor:
    """The first layer with rows of its own: a DSA layer that reads another
    layer's latent rows or top-k keeps a 0-row placeholder."""
    for buffer in buffers:
        if buffer.shape[0] > 0:
            return buffer
    raise NotImplementedError("kv-canary: no layer of this sub-pool keeps rows")


def _retraction_carried(pool: KVCache) -> bool:
    """Whether the label wrapper handles the CPU copy of every token sub-pool
    of ``pool``: a list of per-layer entries, whose chunks a window restore
    can filter when the sub-pool is a window."""
    if isinstance(pool, SWAKVPool):
        return _copy_carries_labels(
            pool.full_kv_pool, window=False
        ) and _copy_carries_labels(pool.swa_kv_pool, window=True)
    # Its copy is its full-attention sub-pool's, beside the state the canary
    # does not label.
    if isinstance(pool, HybridLinearKVPool):
        return _copy_carries_labels(pool.full_kv_pool, window=False)
    return _copy_carries_labels(pool, window=False)


def _copy_carries_labels(sub_pool: object, *, window: bool) -> bool:
    # An NHD MHA pool copies a list of [K, V] chunks per layer, with an FP4
    # pool's per-token scales after them, MXFP8's [K, V, scales]. An HND pool
    # refuses its copy; a vectorized_5d one indexes its pages by slot.
    if isinstance(sub_pool, MHATokenToKVPool):
        return sub_pool.kv_cache_layout == "nhd" and _copy_carries_scales(sub_pool)
    # A DSA pool's copy is a dict. An MLA pool copies a list of latent chunks
    # per layer, each one tensor, which a window restore would index as rows.
    if isinstance(sub_pool, DSATokenToKVPool):
        return False
    if isinstance(sub_pool, MLATokenToKVPool):
        return not window
    return False


def _copy_carries_scales(pool: MHATokenToKVPool) -> bool:
    """Whether ``pool``'s CPU copy moves every per-slot scale its reader
    needs. The MHA copy moves K and V with the per-token scales an FP4 pool
    keeps; MXFP8's moves its block scales with them. Scales a quantization
    method keeps in the native layout are left behind: a restore would pair
    the labels with K and V read against the destination slots' old
    scales."""
    if isinstance(pool, (MHATokenToKVPoolMXFP8, MHATokenToKVPoolFP4)):
        return True
    return pool.native_k_scale_buffer is None


def _dsv4_window_band(
    pool: DeepSeekV4TokenToKVPool,
    *,
    device: torch.device,
    kv_token_id_vs_position_offset: int,
) -> CanaryBand:
    """Only the window sub-pool is labelled, and without a fingerprint: its
    584-byte rows are not a multiple of the fold's 16-byte loads. The c4,
    c128, indexer and compress-state sub-pools are not covered."""
    window = pool.swa_kv_pool
    return CanaryBand(
        kind=PoolKind.SWA,
        # The window allocator reserves one more logical page, so its highest
        # slot is size + logical page size - 1; the physical page may be smaller.
        labels=alloc_canary_buf(
            num_slots=int(window.size + window.global_page_size), device=device
        ),
        real_kv_sources=(),
        addresses=AddressSource.for_static(
            int(window.size + window.global_page_size),
            window.global_page_size,
            swa_map=pool.full_to_swa_index_mapping,
        ),
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
