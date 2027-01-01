"""The canary's storage on static KV pools: one side buffer of label rows per
band, beside the pool."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kv_canary.verify import RealKvSource
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import (
    alloc_canary_buf,
    make_paged_source,
    make_row_source,
    resolve_real_kv_read_bytes,
)
from sglang.srt.kv_canary.pool_patcher.cpu_copy import (
    label_copy_components,
    patch_label_copy,
)
from sglang.srt.kv_canary.storage.api import (
    CanaryBand,
    PoolKind,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.memory.views import (
    MHAKVView,
    MLAKVView,
    label_routing,
    label_view_spec,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache

logger = logging.getLogger(__name__)


def _routed_role_views(pool: KVCache) -> tuple[tuple[str, object], ...] | None:
    """Resolve the complete wrapper, including roles with no local layers."""
    kind = label_routing(pool)
    if kind is None:
        return None
    roles = (IdSpaceKind.FULL,)
    if kind == "full_and_window":
        roles += (IdSpaceKind.SLIDING_WINDOW,)
    router = getattr(pool, "layer_router", None)
    if router is None or len(router.sub_pools()) != len(roles):
        return None
    pairs = []
    for role in roles:
        part = router.sub_pool(role)
        if part is None or part.name != role:
            return None
        try:
            view = router.view(role)
        except KeyError:
            return None
        if view is None:
            return None
        pairs.append((role, view))
    return tuple(pairs)


class StaticCanaryStorage:
    """A static pool's bands: one per token sub-pool its layer router lists
    with a layer in it, each with a label buffer of its own. A window
    sub-pool's band translates token ids through the pool's full-to-window
    table. MHA and MLA sub-pools differ only in the rows a band fingerprints."""

    def __init__(self, *, bands: tuple[CanaryBand, ...]) -> None:
        self._bands = bands

    def bands(self) -> tuple[CanaryBand, ...]:
        return self._bands

    @staticmethod
    def serves(pool: KVCache) -> bool:
        if label_view_spec(pool) is not None:
            return True
        pairs = _routed_role_views(pool)
        return pairs is not None and all(
            label_view_spec(view) is not None for _, view in pairs
        )

    @staticmethod
    def retraction_carried(pool: KVCache) -> bool:
        """Whether ``cpu_tensor`` retraction backup saves and restores labels."""
        if not StaticCanaryStorage.serves(pool):
            return False
        pairs = _routed_role_views(pool)
        if pairs is None:
            return bool(label_copy_components(pool, window=False))
        # Even an empty full route participates in a window pool's CPU copy.
        return all(
            label_copy_components(view, window=role == IdSpaceKind.SLIDING_WINDOW)
            for role, view in pairs
        )

    @classmethod
    def attach(
        cls,
        *,
        pool: KVCache,
        config: CanaryConfig,
        device: torch.device,
        kv_token_id_vs_position_offset: int,
    ) -> StaticCanaryStorage:
        """Allocate one label buffer per active routed sub-pool.
        ``kv_token_id_vs_position_offset`` goes into every
        band (0 for a target pool; 1 for a draft pool, whose input-ids rotation
        shifts the slot-to-token mapping by one)."""
        router = getattr(pool, "layer_router", None)
        if router is None or not cls.serves(pool):
            raise NotImplementedError(
                f"kv-canary: no label storage for pool class {type(pool).__name__}"
            )
        retraction = cls.retraction_carried(pool)
        read_bytes = resolve_real_kv_read_bytes(config)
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
        if retraction:
            for band in bands:
                assert band.sub_pool is not None
                patch_label_copy(
                    router.view(band.sub_pool),
                    labels=band.labels,
                    window_owner=pool if band.kind is PoolKind.SWA else None,
                )
        logger.info(
            "kv-canary static storage: pool=%s read_bytes=%d bands=%s "
            "sources=%s kv_token_id_vs_position_offset=%d carries_retraction=%s",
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
            retraction,
        )
        return cls(bands=bands)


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
    num_slots, sources, fingerprints_v = _slots_and_sources(
        pool, sub_pool=sub_pool, view=view, read_bytes=read_bytes, fold_v=fold_v
    )
    swa_lut = None
    if window:
        swa_lut = getattr(pool, "full_to_swa_index_mapping", None)
        if swa_lut is None:
            raise ValueError(
                "kv-canary: sliding-window band requires registered "
                "full_to_swa_index_mapping"
            )
    return CanaryBand(
        kind=PoolKind.SWA if window else PoolKind.FULL,
        labels=alloc_canary_buf(num_slots=num_slots, device=device),
        real_kv_sources=sources,
        fingerprints_v=fingerprints_v,
        first_slot=view.page_size,
        swa_index_lut=swa_lut,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
        sub_pool=sub_pool,
    )


def _slots_and_sources(
    pool: KVCache, *, sub_pool: str, view: object, read_bytes: int, fold_v: bool
) -> tuple[int, tuple[RealKvSource, ...], bool]:
    """A view's slot count and the bytes its labels fingerprint: the first
    layer's K (and V when folded) of an MHA view, the first layer's latent rows
    of an MLA view, and a DSA view's index keys too."""
    spec = label_view_spec(view)
    if spec is None:
        raise NotImplementedError(
            f"kv-canary: sub-pool {sub_pool!r} of {type(pool).__name__} keeps its rows "
            f"in a {type(view).__name__}; labels cover MHA and MLA rows only"
        )
    # The pool's slots: an HND or vectorized_5d buffer's leading dim counts pages.
    num_slots = view.size + view.page_size
    if spec.rows == "separate_kv":
        sources = _mha_sources(view, read_bytes=read_bytes, fold_v=fold_v)
        return num_slots, sources, fold_v and read_bytes > 0
    if read_bytes == 0:
        return num_slots, (), False
    sources = make_row_source(
        layer_buffer=_first_kept_layer(view.kv_buffer), read_bytes=read_bytes
    )
    if spec.rows == "indexed_latent":
        sources += _index_key_source(view, read_bytes=read_bytes)
    return num_slots, sources, False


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


def _index_key_source(pool: MLAKVView, *, read_bytes: int) -> tuple[RealKvSource, ...]:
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
    # Enforce the storage layout even when called directly, outside the ROCm gate.
    if pool.index_k_fp4 or aiter_can_use_preshuffle_paged_mqa():
        raise NotImplementedError(
            "kv-canary: DSA index keys must be token-major, not HIP FP4 or "
            "AITER preshuffled"
        )
    # Layers reusing top-k keep no local index keys. Their latent KV still
    # contributes to the fingerprint when the entire sub-pool reuses top-k.
    if all(pool.skip_topk_layers):
        return ()
    buffer = _first_kept_layer(pool.index_key_cache.buffer)
    required_slots = pool.size + pool.page_size
    if (
        pool.index_buf_size < pool.size
        or buffer.shape[0] * pool.page_size < required_slots
    ):
        raise NotImplementedError(
            "kv-canary: DSA index key storage covers fewer slots than the KV pool "
            f"(index_buf_size={pool.index_buf_size}, pages={buffer.shape[0]}, "
            f"page_size={pool.page_size}, pool_size={pool.size})"
        )
    return make_paged_source(
        buffer=buffer,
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
