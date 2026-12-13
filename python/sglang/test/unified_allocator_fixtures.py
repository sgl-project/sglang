"""Small unified-pool builders and fakes shared by allocator regression tests."""

from array import array
from types import SimpleNamespace
from typing import AbstractSet, Dict, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.alloc.band import Band
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.pricing import ChainSnapshot, snapshot_chain
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_unified_pools
from sglang.srt.mem_cache.kv.decl import (
    KV_PART,
    FullLifetime,
    MHAGeometry,
    MLAGeometry,
    PartDecl,
    RequestGeometry,
    RequestLifetime,
    StateGeometry,
    StateLifetime,
    WindowLifetime,
    kv_layer_decls,
    sub_pool_name,
    window_sub_pool_name,
)
from sglang.srt.mem_cache.kv.layout.base import SubPoolSpec, layer_rows
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView, MHAView
from sglang.srt.mem_cache.kv.layout.page import PageEnvelopeHostLayout
from sglang.srt.mem_cache.kv.layout.request import RequestSubPoolSpec
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec
from sglang.srt.mem_cache.kv.layout.unit import encode_dtype
from sglang.srt.mem_cache.kv.memory.arena import ArenaBand, KVArena
from sglang.srt.mem_cache.kv.plan import (
    PlannedSubPool,
    draft_parts,
    slot_layout,
    sub_pool_external,
    token_layout,
)
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs
from sglang.srt.mem_cache.layout.fused_draft import FusedDraftPlacement
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import mamba_cache_chunk_size, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.tree_slots import storage_tree_slots, tree_slots_of


def chain_snapshot(allocator) -> ChainSnapshot:
    """A unified chain allocator's band snapshot, as its pricing reads it."""
    return snapshot_chain(
        allocator.bands,
        page_size=allocator.page_size,
        total_bytes=allocator.arena.total_bytes,
    )


def largest_take(allocator, *sub_pools: str) -> int:
    """The most units each of ``sub_pools`` (default: the token sub-pool and every
    window) can take together now, by binary search over `units_fit`; a test oracle."""
    owner, windows, state = allocator.sub_pool_roles()
    if not sub_pools:
        sub_pools = (owner, *windows)
    low, high = 0, max(band.num_pages for band in allocator.bands)
    while low < high:
        mid = (low + high + 1) // 2
        if allocator.units_fit(dict.fromkeys(sub_pools, mid)):
            low = mid
        else:
            high = mid - 1
    return low if sub_pools == (state,) else low * allocator.page_size


def open_float_side(flt, side: str, min_bytes: int) -> int:
    """Move a float's live pages, as a planned layout does (`relocate_into`
    of one packed block), so the gap on ``side`` holds at least ``min_bytes``;
    return the bytes then open on that side."""
    epp = flt.entry_bytes_per_page
    lo, hi = flt._region_bounds_pages()
    live = flt._live_pages()
    pages = -(-min_bytes // epp)
    if side == "low":
        first = lo + pages
        end = first + live
    else:
        end = hi - pages
        first = end - live
    assert lo <= first and end <= hi, "the region cannot open that much"
    flt.relocate_into(first, end)
    gap_low, gap_high = flt._gap_pages()
    return (gap_low if side == "low" else gap_high) * epp


HOLD = "test-hold"


def hold_band(band, key=HOLD) -> None:
    """Keep a band's live pages where they are: none of them moves, and the
    band's extent keeps covering them, though it still reuses holes and
    extends."""
    first, end = band._span_range()
    p2v = band.ids.physical_to_virtual[first:end].tolist()
    band.fix_pages(key, [first + i for i, v in enumerate(p2v) if v >= 0])


def release_band(band, key=HOLD) -> None:
    band.unfix_pages(key)


def hold_every_band(allocator, key=HOLD) -> None:
    for band in allocator.members:
        hold_band(band, key)


def release_every_band(allocator, key=HOLD) -> None:
    for band in allocator.members:
        release_band(band, key)


def setup_allocator_context():
    reset_context()
    args = ServerArgs(model_path="dummy", device="cpu")
    # Mamba cache setup must not resolve the dummy model through Hugging Face.
    args._mamba_cache_chunk_size = 64
    publish(args, role="tokenizer")


def build_swa_pool(*, page_size=1, lazy=True, ratio=(1, 1), total_bytes=None):
    """Full + SWA composite over real CPU pools, 100 pages per side."""
    full_layers, swa_layers = ratio
    bundle = build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=page_size,
        start_layer=0,
        end_layer=full_layers + swa_layers,
        swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
        full_attention_layer_ids=list(range(full_layers)),
        full_max_total_num_tokens=100 * page_size,
        swa_max_total_num_tokens=100 * page_size,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=lazy,
        total_bytes=total_bytes,
    )
    return bundle.token_to_kv_pool_allocator


def build_tri_pool(
    *, page_size=1, lazy=True, ratio=(1, 1), temporal=(1, 4, 8), total_bytes=None
):
    """Full + SWA + Mamba composite over real CPU pools; returns the pool
    bundle and its allocator."""
    full_layers, swa_layers = ratio
    config = SimpleNamespace(
        shape=SimpleNamespace(conv=[(3, 8)], temporal=temporal),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        layers=[0],
    )
    bundle = build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=page_size,
        start_layer=0,
        end_layer=full_layers + swa_layers,
        swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
        full_attention_layer_ids=list(range(full_layers)),
        full_max_total_num_tokens=100 * page_size,
        swa_max_total_num_tokens=100 * page_size,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=lazy,
        mamba_layer_ids=[0],
        mamba2_cache_params=config,
        max_mamba_cache_size=8,
        model_context_len=256 * page_size,
        req_to_token_row_width=256 * page_size + 1,
        max_num_reqs=4,
        enable_mamba_extra_buffer=False,
        enable_mamba_extra_buffer_lazy=False,
        disable_overlap_schedule=True,
        sliding_window_size=32,
        total_bytes=total_bytes,
    )
    return bundle, bundle.token_to_kv_pool_allocator


class FakeKVCache:
    """buf[p] == virtual id stored at physical slot p (-1 free); moves copy it."""

    # A private pool, indexed by the allocator's ids as they are.
    requires_physical_write_loc = False

    def __init__(self, source, name=None):
        # A bare size for a pool no arena moves; else the band of ``source``
        # (a test arena) whose unit moves this buffer follows.
        if name is None:
            size = source
        else:
            size = source.num_entries(name)
            source.follow(name, self)
        # buf[p] == virtual id currently stored at physical slot p (-1 if free).
        self.buf = torch.full((size,), -1, dtype=torch.int64)
        self.allocator = None

    def id_spaces(self):
        return {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}

    def attach_allocator(self, allocator):
        self.allocator = allocator

    def move_units(
        self, dst_pages: torch.Tensor, src_pages: torch.Tensor, page_size: int
    ):
        slots = torch.arange(page_size, device=dst_pages.device)
        dst_loc = (dst_pages[:, None] * page_size + slots).flatten()
        src_loc = (src_pages[:, None] * page_size + slots).flatten()
        self.buf[dst_loc] = self.buf[src_loc].clone()

    def move_kv_cache(self, dst_loc, src_loc):
        self.buf[dst_loc] = self.buf[src_loc].clone()


class FakeUnifiedSWAKVPool:
    def __init__(self, arena: KVArena):
        self.full_kv_pool = FakeKVCache(arena, "full")
        self.swa_kv_pool = FakeKVCache(arena, "swa")
        self.full_to_swa_index_mapping = None

    @property
    def layer_router(self):
        # Its sub-pools by name; no sub-pool plays a role under another name.
        from sglang.srt.mem_cache.kv.router import KVLayerRouter

        return KVLayerRouter.from_layer_maps(
            self, [("full", self.full_kv_pool, {}), ("swa", self.swa_kv_pool, {})]
        )


def token_sub_pool(
    name: str,
    grow_direction: str,
    *,
    geometry,
    layer_num: Optional[int] = None,
    layer_ids: Optional[Sequence[int]] = None,
    fused_draft: Optional[FusedDraftPlacement] = None,
    page_size: int = 1,
) -> PlannedSubPool:
    """A token sub-pool of ``geometry``'s rows over ``layer_ids`` (``layer_num``
    layers from 0 by default) and the rows a fused draft's runners write there,
    laid out as a plan lays out a sub-pool of these parts. A sub-pool other
    than ``full``, the owner, stands for a window."""
    lifetime = FullLifetime() if name == "full" else WindowLifetime(window=64)
    if layer_ids is None:
        layer_ids = range(layer_num)
    target = (
        PartDecl(
            name=geometry.part_name,
            lifetime=lifetime,
            geometry=geometry,
            layer_ids=tuple(layer_ids),
        ),
    )
    parts = target[: bool(layer_ids)] + draft_parts(
        fused_draft, name=name, lifetime=lifetime
    )
    return PlannedSubPool(
        name=name,
        lifetime=lifetime,
        unit=page_size,
        parts=parts,
        layout=token_layout(name, parts, page_size=page_size, layer_major=False),
        grow_direction=grow_direction,
        external=sub_pool_external(name, lifetime),
    )


def slot_sub_pool(
    spec: SubPoolSpec, *, fused_draft: Optional[FusedDraftPlacement] = None
) -> PlannedSubPool:
    """A state or request sub-pool of the typed slots ``spec`` lays out over
    ``spec.layer_num`` layers from 0, and a fused draft's state block there,
    as a plan lays it out."""
    if isinstance(spec, RequestSubPoolSpec):
        lifetime, geometry = RequestLifetime(), RequestGeometry(parts=spec.parts)
    else:
        lifetime = StateLifetime()
        geometry = StateGeometry(
            conv_state_shapes=spec.conv_state_shapes,
            conv_dtype=spec.conv_dtype,
            temporal_state_shape=spec.temporal_state_shape,
            temporal_dtype=spec.temporal_dtype,
            conv_slice_axis=spec.conv_slice_axis,
            extra_parts=spec.extra_parts,
            replay=spec.replay,
        )
    layer_ids = tuple(range(spec.layer_num))
    target = (
        PartDecl(
            name=geometry.part_name,
            lifetime=lifetime,
            geometry=geometry,
            layer_ids=layer_ids,
        ),
    )
    return PlannedSubPool(
        name=spec.name,
        lifetime=lifetime,
        unit=1,
        parts=target[: bool(layer_ids)]
        + draft_parts(fused_draft, name=spec.name, lifetime=lifetime),
        layout=slot_layout(
            name=spec.name,
            spec=spec,
            geometry=geometry,
            layer_ids=layer_ids,
            fused_draft=fused_draft,
        ),
        grow_direction=spec.grow_direction,
        external=sub_pool_external(spec.name, lifetime),
        spec=spec,
    )


class SubPoolArena(KVArena):
    """A test's arena that also remembers the sub-pools it was laid out from,
    and the fused draft placed in them."""

    def __init__(self, sub_pools, *, fused_draft=None, **kwargs):
        super().__init__(**kwargs)
        self._sub_pools = {s.name: s for s in sub_pools}
        self._fused_draft = fused_draft
        self._followers: Dict[str, list] = {}

    def sub_pool(self, name: str) -> PlannedSubPool:
        return self._sub_pools[name]

    def spec(self, name: str):
        """A state or request sub-pool's typed slots."""
        return self._sub_pools[name].spec

    def unit_layout(self, name: str):
        """Sub-pool ``name``'s unit layout, bound as a plan binds it."""
        return self._sub_pools[name].layout

    def view_rows(self, name: str, family: str, owner: str = "target"):
        """Per layer (a draft runner's lanes for its ``owner``), the rows of
        KV family ``family`` a view of sub-pool ``name`` reads."""
        layout = self.unit_layout(name)
        return layer_rows(
            self,
            sub_pool=name,
            layout=layout,
            family=family,
            layer_ids=layout.rows(part=KV_PART, family=family, owner=owner).layer_ids,
            owner=owner,
        )

    def follow(self, name: str, fake) -> None:
        """Let a fake view's payload follow this band's unit moves."""
        self._followers.setdefault(name, []).append(fake)

    def move_units(self, name, dst, src) -> None:
        super().move_units(name, dst, src)
        for fake in self._followers.get(name, ()):
            fake.move_units(dst, src, self.band(name).unit_entries)


def arena_of(
    sub_pools,
    *,
    total_bytes: int,
    device,
    page_size: int = 1,
    enable_memory_saver: bool = False,
    post_capture_active: bool = False,
    fused_draft: Optional[FusedDraftPlacement] = None,
) -> SubPoolArena:
    """An arena over hand-built sub-pools, as a plan of them lays it out: a
    token sub-pool (`token_sub_pool`) in pages of ``page_size`` tokens, its
    parts laid out again for them; a state or request sub-pool, planned or
    given by its typed slots' spec (`slot_sub_pool`), in entries."""
    placed = []
    for s in sub_pools:
        if isinstance(s, SubPoolSpec):
            part = None if fused_draft is None else fused_draft.parts.get(s.name)
            draft = s.draft if isinstance(s, MambaSubPoolSpec) else None
            assert draft == part, (
                f"sub-pool {s.name!r}: its draft part {draft} is not the fused "
                f"draft placement's {part}"
            )
            s = slot_sub_pool(s, fused_draft=fused_draft)
        elif s.spec is None:
            drafts = tuple(p for p in s.parts if p.owner != "target")
            assert drafts == draft_parts(
                fused_draft, name=s.name, lifetime=s.lifetime
            ), f"sub-pool {s.name!r}: its draft parts are not the placement's"
            s = msgspec.structs.replace(
                s,
                unit=page_size,
                layout=token_layout(
                    s.name, s.parts, page_size=page_size, layer_major=False
                ),
            )
        placed.append(s)
    bands = [
        ArenaBand(
            name=s.name,
            entry_bytes=s.layout.entry_bytes,
            unit_entries=s.unit,
            grow_direction=s.grow_direction,
            # Token units are handed out zeroed, state slots as they are.
            zero_on_handout=not isinstance(s.lifetime, StateLifetime),
        )
        for s in placed
    ]
    return SubPoolArena(
        placed,
        fused_draft=fused_draft,
        bands=bands,
        total_bytes=total_bytes,
        sink_bytes=max(b.unit_bytes for b in bands),
        device=device,
        enable_memory_saver=enable_memory_saver,
        backed_after_capture=post_capture_active,
    )


def storage_parts(storage) -> SimpleNamespace:
    """A built KV storage's parts, under the names the runtime holds them by."""
    allocator = storage.allocator
    return SimpleNamespace(
        storage=storage,
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=allocator.get_kvcache(),
        arena=allocator.arena,
        req_to_token_pool=storage.requests,
    )


def plan_stand_in(arena: SubPoolArena, fused_draft=None) -> SimpleNamespace:
    """What draft binding reads of a plan, over a test arena's sub-pools."""
    return SimpleNamespace(
        fused_draft=fused_draft,
        unit_layout=arena.unit_layout,
        sub_pool=arena.sub_pool,
    )


def stand_in_views(roles: ChainRoles, kvcache, state=None) -> Dict[str, object]:
    """The sub-pool views a test's stand-in KV pool holds, by sub-pool name:
    what `ChainAllocator` takes as `views`."""
    views = {roles.owner: kvcache.full_kv_pool}
    if roles.window is not None:
        views[roles.window] = kvcache.swa_kv_pool
    if roles.state is not None:
        views[roles.state] = state
    return views


def build_paged_band_pair(
    *,
    page_size: int,
    n_full_pages=16,
    n_swa_pages=8,
    full_layer_num=2,
    swa_layer_num=2,
):
    """Peered full (grows up) and SWA (grows down) paged `Band`s over one CPU
    arena; returns ``(arena, full, swa, full_kv, swa_kv)``."""
    geometry = MHAGeometry(
        head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.float16
    )
    full = token_sub_pool("full", "up", geometry=geometry, layer_num=full_layer_num)
    swa = token_sub_pool("swa", "down", geometry=geometry, layer_num=swa_layer_num)
    total = (
        n_full_pages * page_size * full.layout.entry_bytes
        + n_swa_pages * page_size * swa.layout.entry_bytes
    )
    arena = arena_of(
        [full, swa],
        total_bytes=total,
        device="cpu",
        enable_memory_saver=False,
        page_size=page_size,
    )
    full_kv = FakeKVCache(arena, "full")
    swa_kv = FakeKVCache(arena, "swa")
    full = Band(
        arena=arena,
        sub_pool_name="full",
        device="cpu",
        is_id_owner=True,
        page_size=page_size,
    )
    swa = Band(
        arena=arena,
        sub_pool_name="swa",
        device="cpu",
        is_id_owner=True,
        page_size=page_size,
    )
    full.bind_peer(swa)
    swa.bind_peer(full)
    return arena, full, swa, full_kv, swa_kv


def build_window_chain(
    *,
    n_full_slots=32,
    n_swa_slots=16,
    full_layer_num=4,
    swa_layer_num=2,
    head_num=2,
    head_dim=4,
    page_size=1,
):
    """A full + SWA `ChainAllocator` over a CPU arena and a stand-in KV pool;
    returns ``(arena, allocator, kvcache)``."""
    geometry = MHAGeometry(
        head_num=head_num,
        head_dim=head_dim,
        v_head_dim=head_dim,
        kv_cache_dtype=torch.float16,
    )
    full = token_sub_pool("full", "up", geometry=geometry, layer_num=full_layer_num)
    swa = token_sub_pool("swa", "down", geometry=geometry, layer_num=swa_layer_num)
    total = (
        n_full_slots * full.layout.entry_bytes + n_swa_slots * swa.layout.entry_bytes
    )
    arena = arena_of(
        [full, swa],
        total_bytes=total,
        device="cpu",
        enable_memory_saver=False,
        page_size=page_size,
    )
    kvcache = FakeUnifiedSWAKVPool(arena)
    roles = ChainRoles(owner="full", window="swa")
    allocator = ChainAllocator(
        roles=roles,
        arena=arena,
        kvcache=kvcache,
        views=stand_in_views(roles, kvcache),
        device="cpu",
        full_max_total_num_tokens=n_full_slots,
        swa_max_total_num_tokens=n_swa_slots,
        page_size=page_size,
        need_sort=False,
        forward_stream=None,
    )
    return arena, allocator, kvcache


def tri_sub_pools(
    full_layer_num=4, swa_layer_num=2, state_layer_num=2, head_num=2, head_dim=4
):
    """A full (grows down), window (floats) and state (grows up) sub-pool."""
    geometry = MHAGeometry(
        head_num=head_num,
        head_dim=head_dim,
        v_head_dim=head_dim,
        kv_cache_dtype=torch.float16,
    )
    full = token_sub_pool("full", "down", geometry=geometry, layer_num=full_layer_num)
    swa = token_sub_pool("swa", "float", geometry=geometry, layer_num=swa_layer_num)
    mamba = MambaSubPoolSpec(
        name="mamba",
        layer_num=state_layer_num,
        conv_state_shapes=((3, 8),),
        conv_dtype=torch.bfloat16,
        temporal_state_shape=(0, 0, 0),  # Inkling: conv-only, no SSM state
        temporal_dtype=torch.float32,
        grow_direction="up",
    )
    return full, swa, mamba


def build_swa_cache(
    *,
    occupancy=96,
    lazy=True,
    page_size=1,
    ratio=(1, 1),
    total_bytes=None,
    sessions=False,
    window=None,
):
    if total_bytes is None:
        # These eviction fixtures reserve 100 pages of byte space including
        # sinks, leaving 99 joint pages for the pressure-sensitive scenarios.
        total_bytes = 100 * page_size * sum(ratio) * 32
    allocator = build_swa_pool(
        page_size=page_size, lazy=lazy, ratio=ratio, total_bytes=total_bytes
    )
    req_pool = ReqToTokenPool(
        size=4,
        row_width=256 * page_size,
        device="cpu",
        enable_memory_saver=False,
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            enable_session_radix_cache=sessions,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            sliding_window_size=128 * page_size if window is None else window,
            tree_slots=storage_tree_slots(
                allocator.storage,
                window=128 * page_size if window is None else window,
            ),
        )
    )
    slots = allocator.alloc(occupancy * page_size)
    assert slots is not None, "Fixture allocation must fit"
    for i in range(occupancy):
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", range(i * 1000, i * 1000 + page_size))),
                value=slots[i * page_size : (i + 1) * page_size],
            )
        )
    return allocator, cache


def build_tri_cache(
    *,
    lazy=True,
    temporal=(0, 0, 0),
    page_size=1,
    ratio=(1, 1),
    sessions=False,
    state_cache=True,
    total_bytes=None,
):
    bundle, a = build_tri_pool(
        page_size=page_size,
        lazy=lazy,
        ratio=ratio,
        temporal=temporal,
        total_bytes=total_bytes,
    )
    c = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=bundle.req_to_token_pool,
            token_to_kv_pool_allocator=a,
            page_size=page_size,
            sliding_window_size=128 * page_size,
            tree_slots=storage_tree_slots(
                a.storage,
                window=128 * page_size,
                components=(
                    (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA)
                    if state_cache
                    else (ComponentType.FULL, ComponentType.SWA)
                ),
            ),
            enable_session_radix_cache=sessions,
        )
    )
    return bundle, a, c


class UnifiedGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """A small test model for the unified pool builder.

    ``chain`` names its kinds: "swa" (full + window), "mamba" (full + state) or
    "tri" (full + window + state); the layer ids given per kind must match.
    ``byte_budget`` is the complete device-storage budget;
    without it the token capacities size the buffer.
    """

    chain: str
    full_layer_ids: Tuple[int, ...]
    swa_layer_ids: Tuple[int, ...] = ()
    state_layer_ids: Tuple[int, ...] = ()
    start_layer: int = 0
    end_layer: Optional[int] = None
    mla: bool = False
    head_num: int = 1
    head_dim: int = 8
    v_head_dim: Optional[int] = None
    swa_head_num: int = 1
    swa_head_dim: int = 8
    swa_v_head_dim: Optional[int] = None
    kv_lora_rank: int = 16
    qk_rope_head_dim: int = 8
    kv_cache_dtype: torch.dtype = torch.float16
    page_size: int = 1
    window: int = 32
    conv_shapes: Tuple[Tuple[int, ...], ...] = ((3, 8),)
    conv_dtype: torch.dtype = torch.bfloat16
    temporal_shape: Tuple[int, ...] = (1, 4, 8)
    temporal_dtype: torch.dtype = torch.float32
    # Set on the cache-params source only when not None, as model configs that
    # carry the attribute do.
    conv_slice_axis: Optional[int] = None
    fused_draft: Optional[FusedDraftPlacement] = None
    # Draft tokens a verify step checks; set, state sub-pools keep their verify
    # scratch in request entries.
    speculative_num_draft_tokens: Optional[int] = None
    full_tokens: int = 64
    swa_tokens: int = 64
    state_slots: int = 8
    byte_budget: Optional[int] = None
    context_len: int = 256
    # The request table's row width; unset is context_len + 1.
    req_to_token_row_width: Optional[int] = None
    max_num_reqs: int = 4
    lazy: bool = True
    # Paged extend and decode launch device kernels; their callers need "cuda".
    device: str = "cpu"
    # Lay every token sub-pool out layer by layer.
    layer_major: bool = False


def _state_cache_params(geometry: UnifiedGeometry) -> SimpleNamespace:
    shape = SimpleNamespace(
        conv=[tuple(s) for s in geometry.conv_shapes],
        temporal=tuple(geometry.temporal_shape),
    )
    if geometry.conv_slice_axis is not None:
        shape.conv_slice_axis = geometry.conv_slice_axis
    return SimpleNamespace(
        shape=shape,
        dtype=SimpleNamespace(
            conv=geometry.conv_dtype, temporal=geometry.temporal_dtype
        ),
        layers=list(geometry.state_layer_ids),
    )


def build_test_unified_pools(
    *,
    device,
    kv_cache_dtype,
    page_size,
    start_layer,
    end_layer,
    full_attention_layer_ids,
    head_num,
    head_dim,
    v_head_dim=None,
    use_mla_backend=False,
    kv_lora_rank=None,
    qk_rope_head_dim=None,
    swa_attention_layer_ids=(),
    swa_head_num=None,
    swa_head_dim=None,
    swa_v_head_dim=None,
    sliding_window_size=None,
    mamba_layer_ids=(),
    mamba2_cache_params=None,
    max_mamba_cache_size=0,
    full_max_total_num_tokens=None,
    max_total_num_tokens=None,
    swa_max_total_num_tokens=None,
    total_bytes=None,
    unified_total_bytes=None,
    model_context_len=None,
    req_to_token_row_width=0,
    max_num_reqs=1,
    enable_memory_saver=False,
    post_capture_active=False,
    need_sort=False,
    forward_stream=None,
    lazy_compaction=True,
    is_draft_worker=False,
    enable_mamba_extra_buffer=False,
    enable_mamba_extra_buffer_lazy=False,
    speculative_num_draft_tokens=None,
    disable_overlap_schedule=True,
    decode_pre_alloc_size=0,
    mamba_full_memory_ratio=None,
    fused_draft=None,
):
    """Build a unified pool stack from flat model arguments: the layer ids given
    for each kind (full, sliding-window, state) decide the sub-pools."""
    if use_mla_backend:
        full_geometry = MLAGeometry(
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )
    else:
        full_geometry = MHAGeometry(
            head_num=head_num,
            head_dim=head_dim,
            v_head_dim=v_head_dim if v_head_dim is not None else head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )
    window_geometry = None
    if swa_attention_layer_ids:
        window_geometry = MHAGeometry(
            head_num=swa_head_num,
            head_dim=swa_head_dim,
            v_head_dim=swa_v_head_dim if swa_v_head_dim is not None else swa_head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )
    decls = kv_layer_decls(
        full_layer_ids=full_attention_layer_ids,
        full_geometry=full_geometry,
        window_layer_ids=swa_attention_layer_ids,
        window_geometry=window_geometry,
        window=sliding_window_size,
        state_layer_ids=mamba_layer_ids,
        state_geometry=(
            StateGeometry.of(mamba2_cache_params) if mamba_layer_ids else None
        ),
        checkpoint_interval=mamba_cache_chunk_size() if mamba_layer_ids else None,
    )
    sizing = KVSizingInputs(
        budget_bytes=total_bytes if total_bytes is not None else unified_total_bytes,
        full_tokens=(
            full_max_total_num_tokens
            if full_max_total_num_tokens is not None
            else max_total_num_tokens
        ),
        window_tokens=swa_max_total_num_tokens,
        state_slots=max_mamba_cache_size,
        context_len=model_context_len,
        req_to_token_row_width=req_to_token_row_width,
        floor_window=sliding_window_size,
        alignment=1,
    )
    ctx = UnifiedBuildContext(
        device=device,
        start_layer=start_layer,
        end_layer=end_layer,
        enable_memory_saver=enable_memory_saver,
        need_sort=need_sort,
        lazy_compaction=lazy_compaction,
        forward_stream=forward_stream,
        post_capture_active=post_capture_active,
        is_draft_worker=is_draft_worker,
        head_num=head_num,
        head_dim=head_dim,
        max_num_reqs=max_num_reqs,
        state_cache_params=mamba2_cache_params,
        enable_mamba_extra_buffer=enable_mamba_extra_buffer,
        enable_mamba_extra_buffer_lazy=enable_mamba_extra_buffer_lazy,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        launches_before_result=not disable_overlap_schedule,
        decode_pre_alloc_size=decode_pre_alloc_size,
        mamba_full_memory_ratio=mamba_full_memory_ratio,
    )
    return storage_parts(
        build_unified_pools(
            decls=decls,
            page_size=page_size,
            sizing=sizing,
            ctx=ctx,
            fused_draft=fused_draft,
        )
    )


def build_unified_bundle(geometry: UnifiedGeometry):
    """Build the unified pool stack a geometry describes, through the
    declarations, plan, sizing and builder production uses."""
    g = geometry
    layer_ids = g.full_layer_ids + g.swa_layer_ids + g.state_layer_ids
    if g.mla:
        full_geometry = MLAGeometry(
            kv_lora_rank=g.kv_lora_rank,
            qk_rope_head_dim=g.qk_rope_head_dim,
            kv_cache_dtype=g.kv_cache_dtype,
        )
    else:
        full_geometry = MHAGeometry(
            head_num=g.head_num,
            head_dim=g.head_dim,
            v_head_dim=g.v_head_dim if g.v_head_dim is not None else g.head_dim,
            kv_cache_dtype=g.kv_cache_dtype,
        )
    cache_params = _state_cache_params(g) if g.state_layer_ids else None
    decls = kv_layer_decls(
        full_layer_ids=g.full_layer_ids,
        full_geometry=full_geometry,
        window_layer_ids=g.swa_layer_ids,
        window_geometry=MHAGeometry(
            head_num=g.swa_head_num,
            head_dim=g.swa_head_dim,
            v_head_dim=(
                g.swa_v_head_dim if g.swa_v_head_dim is not None else g.swa_head_dim
            ),
            kv_cache_dtype=g.kv_cache_dtype,
        ),
        window=g.window,
        state_layer_ids=g.state_layer_ids,
        state_geometry=(
            StateGeometry.of(cache_params) if cache_params is not None else None
        ),
        checkpoint_interval=mamba_cache_chunk_size() if g.state_layer_ids else None,
    )
    by_tokens = g.byte_budget is None or bool(g.state_layer_ids)
    req_to_token_row_width = (
        g.req_to_token_row_width
        if g.req_to_token_row_width is not None
        else g.context_len + 1
    )
    sizing = KVSizingInputs(
        budget_bytes=g.byte_budget,
        full_tokens=g.full_tokens if by_tokens else None,
        window_tokens=g.swa_tokens if by_tokens and g.swa_layer_ids else None,
        state_slots=g.state_slots if g.state_layer_ids else 0,
        context_len=g.context_len,
        req_to_token_row_width=req_to_token_row_width,
        floor_window=g.window if g.swa_layer_ids else None,
        alignment=1,
    )
    ctx = UnifiedBuildContext(
        device=g.device,
        start_layer=g.start_layer,
        end_layer=g.end_layer if g.end_layer is not None else max(layer_ids) + 1,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=g.lazy,
        head_num=g.head_num,
        head_dim=g.head_dim,
        max_num_reqs=g.max_num_reqs,
        state_cache_params=cache_params,
        speculative_num_draft_tokens=g.speculative_num_draft_tokens,
    )
    return storage_parts(
        build_unified_pools(
            decls=decls,
            page_size=g.page_size,
            sizing=sizing,
            ctx=ctx,
            fused_draft=g.fused_draft,
            layer_major=frozenset(
                sub_pool_name(part.lifetime)
                for decl in decls
                for part in decl.parts
                if g.layer_major
                and isinstance(part.lifetime, (FullLifetime, WindowLifetime))
            ),
        )
    )


def build_mamba_pool(*, page_size=1, lazy=True, mla=False, ratio=(1, 1), state_slots=8):
    """Full + state composite over real CPU pools; returns the pool bundle and
    its allocator."""
    full_layers, state_layers = ratio
    bundle = build_unified_bundle(
        UnifiedGeometry(
            chain="mamba",
            full_layer_ids=tuple(range(full_layers)),
            state_layer_ids=tuple(range(full_layers, full_layers + state_layers)),
            mla=mla,
            page_size=page_size,
            full_tokens=100 * page_size,
            context_len=256 * page_size,
            lazy=lazy,
            state_slots=state_slots,
        )
    )
    return bundle, bundle.token_to_kv_pool_allocator


def build_mamba_cache(
    *, page_size=1, lazy=True, mla=False, ratio=(1, 1), state_slots=8
):
    bundle, allocator = build_mamba_pool(
        page_size=page_size, lazy=lazy, mla=mla, ratio=ratio, state_slots=state_slots
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=bundle.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.MAMBA)),
        )
    )
    return bundle, allocator, cache


def _view_summary(view: torch.Tensor) -> tuple:
    return (
        view.storage_offset() * view.element_size(),
        tuple(view.shape),
        tuple(view.stride()),
        str(view.dtype),
    )


def _ends_summary(views) -> tuple:
    """First and last layer of a per-layer view list."""
    return (_view_summary(views[0]), _view_summary(views[-1]))


def _draft_rows(arena: KVArena, plan, name: str) -> Tuple[list, list]:
    """The fused draft's K and V rows in sub-pool ``name``, lane by lane, as
    each runner's draft view reads its lanes."""
    layout = plan.unit_layout(name)
    k, v = [], []
    for rows in layout.types:
        if rows.owner != "target" and rows.family == "k":
            view = DraftMHAView(
                arena=arena,
                sub_pool=name,
                layout=layout,
                part=plan.sub_pool(name).part(KV_PART, owner=rows.owner),
                layer_lanes=dict(enumerate(rows.layer_ids)),
            )
            k += view.k_buffer
            v += view.v_buffer
    return k, v


def _sub_pool_summary(arena: KVArena, plan, sub_pool, view) -> dict:
    out = {
        "layer_num": len(sub_pool.layer_ids),
        "entry_bytes": sub_pool.layout.entry_bytes,
        "max_slots": arena.num_entries(sub_pool.name),
        "min_slot_index": arena.first_entry(sub_pool.name),
    }
    if isinstance(sub_pool.lifetime, StateLifetime):
        spec = sub_pool.spec
        conv, temporal = spec.views(arena)
        out["state"] = (
            tuple(tuple(s) for s in spec.conv_state_shapes),
            str(spec.conv_dtype),
            tuple(spec.temporal_state_shape),
            str(spec.temporal_dtype),
            spec.conv_slice_axis,
        )
        out["views"] = {
            "conv": tuple(_view_summary(v) for v in conv),
            "temporal": _view_summary(temporal),
        }
        if spec.draft is not None:
            d_conv, d_temporal = spec.draft_views(arena)
            out["views"]["draft_conv"] = tuple(_view_summary(v) for v in d_conv)
            out["views"]["draft_temporal"] = _view_summary(d_temporal)
        return out
    if isinstance(sub_pool.lifetime, RequestLifetime):
        spec = sub_pool.spec
        layout = spec.entry_layout()
        out["alignment"] = {
            "base": layout.base_alignment,
            "offset": layout.alignment,
            "pitch_multiple": spec.pitch_multiple,
            "rows": tuple(spec.row_alignments),
            "offsets": tuple(spec.offset_alignments),
        }
        out["parts"] = tuple(
            (
                p.name,
                layout.offsets[p.name],
                layout.layer_strides[p.name],
                len(p.layer_ids),
                tuple(p.shape),
                str(p.dtype),
            )
            for p in spec.parts
        )
        layered = {p.name for p in spec.parts if p.layer_ids}
        out["views"] = {
            name: _ends_summary(view) if name in layered else _view_summary(view)
            for name, view in spec.part_views(arena).items()
        }
        return out
    if isinstance(view, MHAView):
        out["views"] = {
            "k": _ends_summary(view.k_buffer),
            "v": _ends_summary(view.v_buffer),
        }
    else:
        out["views"] = {"kv": _ends_summary(view.kv_buffer)}
    if any(part.owner != "target" for part in sub_pool.parts):
        d_k, d_v = _draft_rows(arena, plan, sub_pool.name)
        out["views"]["draft_k"] = _ends_summary(d_k)
        out["views"]["draft_v"] = _ends_summary(d_v)
    return out


def _chain_members(allocator) -> Dict[str, object]:
    """The composite's band allocators, low byte end first, by walking the
    neighbour links its chain wiring set up."""
    member = allocator.full_attn_allocator
    while member.low_peer is not None:
        member = member.low_peer
    members = {}
    while member is not None:
        members[member.sub_pool_name] = member
        member = member.high_peer
    return members


def _member_summary(member) -> tuple:
    return (
        member.grow_direction,
        member.num_pages,
        member.min_page_index,
        member.ids.num_virtual_ids,
        member.entry_bytes_per_page,
    )


def _kv_pools(bundle) -> Dict[str, object]:
    router = bundle.token_to_kv_pool.layer_router
    pools = {
        sub_pool.name: router.view(sub_pool.name) for sub_pool in router.sub_pools()
    }
    state = bundle.token_to_kv_pool_allocator.state
    if state is not None:
        pools[state.sub_pool] = state.pool
    return pools


def _pool_summary(pool, raw_base: int) -> dict:
    ptrs, lens, items = pool.get_contiguous_buf_infos()
    out = {
        "buf_infos": tuple(
            (ptr - raw_base, length, item)
            for ptr, length, item in zip(ptrs, lens, items)
        ),
        "host_capacity": (pool.host_capacity_tokens, pool.host_capacity_bytes),
    }
    if isinstance(pool, MHAView):
        out["page_envelope"] = tuple(pool.get_page_envelope_buffer().shape)
    return out


def _layer_maps(bundle) -> dict:
    """Each token layer's index in its view; with a window, and whether it
    is a window layer."""
    router = bundle.token_to_kv_pool.layer_router
    owner = router.sub_pools()[0].name
    routes = {gid: router.route(gid) for gid in router.layer_ids()}
    if len(router.sub_pools()) > 1:
        kv_map = tuple(
            sorted(
                (gid, route.index, route.sub_pool != owner)
                for gid, route in routes.items()
            )
        )
    else:
        kv_map = tuple(sorted((gid, route.index) for gid, route in routes.items()))
    out = {"kv": kv_map}
    state = bundle.token_to_kv_pool_allocator.state
    if state is not None:
        out["state"] = tuple(sorted(state.layer_map.items()))
    return out


def _capacity_summary(bundle) -> dict:
    allocator = bundle.token_to_kv_pool_allocator
    out = {
        "available": largest_take(allocator),
        "size_full": allocator.size_full,
        "draft_virtual_id_space": allocator.draft_virtual_id_space,
    }
    if allocator.has_window_pool:
        out["size_swa"] = allocator.size_swa
    if allocator.state is not None:
        out["state_slots"] = allocator.state_slots.size
    return out


def _band_facts(arena: KVArena) -> dict:
    """Each band's entry, unit, end, zeroing on hand-out and whole-unit copies."""
    return {
        b.name: (
            b.entry_bytes,
            b.unit_entries,
            b.grow_direction,
            b.zero_on_handout,
            b.copies_whole_units,
        )
        for b in arena.bands
    }


def _region_facts(region, raw_base: int) -> dict:
    facts = msgspec.structs.asdict(region)
    facts["ptrs"] = tuple(ptr - raw_base for ptr in region.ptrs)
    return facts


def _consumer_facts(storage, raw_base: int) -> dict:
    """What PD and HiCache take of the sub-pools: the memory a PD peer
    registers (the owner's KV entries, then each state entry in wire order),
    per sub-pool whether a host copy takes page envelopes or the view's
    projection, and the tag L3 files the pages under."""
    entries = tuple(
        (
            e.state_type,
            e.key,
            e.sub_pool,
            e.part,
            _region_facts(storage.regions(e.sub_pool, part=e.part), raw_base),
        )
        for e in storage.wire_entries()
    )
    host = {}
    for name in storage.sub_pool_names():
        layout = storage.host_layout(name)
        host[name] = (
            ("envelope", tuple(layout.buffer.shape))
            if isinstance(layout, PageEnvelopeHostLayout)
            else ("projection", layout.device_layer_num)
        )
    return {
        "pd": {
            "kv": _region_facts(storage.regions(storage.owner), raw_base),
            "entries": entries,
        },
        "host": host,
        "storage_format_tag": storage.storage_format_tag(),
    }


def _unit_layout_facts(plan) -> dict:
    """Each sub-pool's unit layout, owner first, the plan's identity and
    whether its peers and host stores must state that identity."""
    return {
        "unit_layouts": {
            s.name: msgspec.to_builtins(plan.unit_layout(s.name), enc_hook=encode_dtype)
            for s in plan.owner_first()
        },
        "layout_identity": plan.layout_identity(),
        "requires_layout_identity": plan.uses_new_features(),
    }


def unified_layout_summary(bundle) -> dict:
    """Plain data describing a built unified pool stack's byte layout: chain,
    bands, entries, views, envelopes, slot bounds, what PD and HiCache take,
    unit layouts and their identity, and empty capacities."""
    arena = bundle.arena
    plan = bundle.token_to_kv_pool_allocator.storage.plan
    sub_pools = [plan.sub_pool(band.name) for band in arena.bands]
    views = _kv_pools(bundle)
    raw_base = arena.raw.data_ptr()
    out = {
        "chain": tuple((b.name, b.grow_direction) for b in arena.bands),
        "bands": _band_facts(arena),
        "total_bytes": arena.total_bytes,
        "reserved_floor": plan.sink_bytes(),
        "active_allocation_bytes": arena.accessible_bytes,
        "sub_pools": {
            s.name: _sub_pool_summary(arena, plan, s, views.get(s.name))
            for s in sub_pools
        },
        "members": {
            name: _member_summary(m)
            for name, m in _chain_members(bundle.token_to_kv_pool_allocator).items()
        },
        "pools": {name: _pool_summary(p, raw_base) for name, p in views.items()},
        "layer_maps": _layer_maps(bundle),
        "capacity": _capacity_summary(bundle),
        **_consumer_facts(bundle.storage, raw_base),
        **_unit_layout_facts(plan),
    }
    if bundle.token_to_kv_pool_allocator.state is None:
        # Only a plan without state resizes after capture, where the backing
        # re-checks the stored floor.
        out["bs1_floor_terms"] = tuple(bundle.token_to_kv_pool._bs1_floor_terms)
    return out


# -- fused draft layouts --------------------------------------------------------


def build_declared_bundle(
    decls,
    *,
    page_size: int,
    full_tokens: int,
    window_tokens: Optional[int] = None,
    state_slots: int = 0,
    state_cache_params=None,
    fused_draft: Optional[FusedDraftPlacement] = None,
    max_num_reqs: int = 4,
    context_len: int = 256,
    speculative_num_draft_tokens: Optional[int] = None,
    layer_major: AbstractSet[str] = frozenset(),
    parts: Sequence[PartDecl] = (),
    layout_only: bool = False,
):
    """Build the unified pool stack for arbitrary declarations, sized by token
    and slot counts, through the plan, sizing and builder production uses;
    the sub-pools ``layer_major`` names are laid out layer by layer, and
    ``parts`` are kept beside the layers' and the draft's. A build checks its
    writers as serving does (`check_writers`) unless the caller's
    declarations are an arithmetic shape no writer fills and it says so
    (``layout_only``)."""
    layer_ids = sorted({d.layer_id for d in decls})
    sizing = KVSizingInputs(
        full_tokens=full_tokens,
        window_tokens=window_tokens,
        state_slots=state_slots,
        context_len=context_len,
        req_to_token_row_width=context_len + 1,
        alignment=1,
    )
    ctx = UnifiedBuildContext(
        device="cpu",
        start_layer=0,
        end_layer=max(layer_ids) + 1,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
        head_num=1,
        head_dim=8,
        max_num_reqs=max_num_reqs,
        state_cache_params=state_cache_params,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        layout_only=layout_only,
    )
    return storage_parts(
        build_unified_pools(
            decls=decls,
            page_size=page_size,
            sizing=sizing,
            ctx=ctx,
            fused_draft=fused_draft,
            layer_major=layer_major,
            parts=parts,
        )
    )


def bind_test_draft(
    bundle,
    placement: FusedDraftPlacement,
    runner: int,
    *,
    kv_layer_ids,
    window_layer_ids=(),
    state_layer_ids=(),
    num_depths: int = 1,
):
    """Bind draft runner ``runner`` to its fused lanes through the production
    binders, with the draft model's facts the binders read given directly:
    its attention layer ids, the ids its config routes to the window side and
    the depth ids that keep recurrent state."""
    from unittest.mock import patch

    from sglang.srt.mem_cache import unified_draft_pool

    allocator = bundle.token_to_kv_pool_allocator
    model_config = SimpleNamespace(num_nextn_predict_layers=num_depths)
    with (
        patch.object(
            unified_draft_pool,
            "draft_kv_layer_ids",
            lambda model: list(kv_layer_ids),
        ),
        patch.object(
            unified_draft_pool,
            "draft_swa_layer_ids",
            lambda mc: tuple(window_layer_ids),
        ),
        patch.object(
            unified_draft_pool,
            "draft_state_layer_ids",
            lambda mc, num_depths: tuple(state_layer_ids),
        ),
    ):
        return unified_draft_pool.bind_fused_draft(
            placement=placement,
            runner=runner,
            arena=allocator.arena,
            plan=allocator.plan,
            owner=allocator.roles.owner,
            target_state=allocator.state,
            model=None,
            model_config=model_config,
            req_to_token_pool=bundle.req_to_token_pool,
            page_size=allocator.page_size,
        )


def _bytes_fact(tensor: Optional[torch.Tensor], raw_base: int):
    """Where a view sits in the arena and how it walks it: byte offset from
    the arena's first byte, shape, element strides and dtype."""
    if tensor is None:
        return None
    return (
        # A view with no elements addresses no byte, so it has no offset.
        tensor.data_ptr() - raw_base if tensor.numel() else None,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
    )


def _layer_facts(layer, raw_base: int) -> dict:
    """A routed layer's key (or latent) and value, as its readers take them,
    and their MXFP8 block scales where the view stores them."""
    try:
        value = layer.value()
    except NotImplementedError:
        value = None
    out = {
        "key": _bytes_fact(layer.key(), raw_base),
        "value": _bytes_fact(value, raw_base),
    }
    if isinstance(layer.view, MHAView) and layer.view.is_mxfp8:
        out["scales"] = tuple(_bytes_fact(s, raw_base) for s in layer.kv_scales())
    return out


def _router_facts(router, raw_base: int) -> dict:
    """Every routed layer of a pool: its sub-pool, its index there and the
    bytes of its views, then each sub-pool's view facts."""
    layers = {}
    for layer_id in router.layer_ids():
        layer = router.layer(layer_id)
        layers[layer_id] = {
            "sub_pool": layer.route.sub_pool,
            "index": layer.route.index,
            **_layer_facts(layer, raw_base),
        }
    views = {}
    for sub_pool in router.sub_pools():
        view = router.view(sub_pool.name)
        # Facts a view states, where its kind states them (a target view
        # replicates no tokens, and a latent view has no head count).
        views[sub_pool.name] = {
            "layer_ids": tuple(sub_pool.layer_ids),
            "token_replicas": getattr(view, "token_replicas", 1),
            "head_num": getattr(view, "head_num", None),
            "head_dim": getattr(view, "head_dim", None),
            "dtype": str(view.dtype),
        }
    return {"layers": layers, "views": views}


def _state_facts(pool, raw_base: int) -> dict:
    cache = pool.mamba_cache
    out = {
        "conv": tuple(_bytes_fact(c, raw_base) for c in cache.conv),
        "temporal": _bytes_fact(cache.temporal, raw_base),
    }
    extra = getattr(pool, "extra_views", None) or {}
    if extra:
        out["extra"] = {name: _bytes_fact(v, raw_base) for name, v in extra.items()}
    return out


def _draft_id_facts(bundle, pool) -> dict:
    """How a fused draft runner's ids name its rows: per sub-pool, the write
    of a page-spanning run of virtual token ids once virtual pages 1..3 sit on
    physical pages 5, 3 and 7, and the head of its expanded read table."""
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds

    allocator = bundle.token_to_kv_pool_allocator
    runner_ids = RunnerIds(
        req_to_token=bundle.req_to_token_pool.req_to_token,
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=pool,
        page_size=allocator.page_size,
        device="cpu",
        is_draft_worker=True,
    )
    page = allocator.page_size
    out = {"is_fused_draft": runner_ids.is_fused_draft}
    for name, space in sorted(runner_ids._spaces.items()):
        # Over how many logical tokens each stored row repeats (1: none).
        key = space.key
        replicated = isinstance(key, tuple) and len(key) == 3 and key[1] == "replicated"
        out[name] = {"token_replicas": key[2] if replicated else 1}
    for name, band in (
        (allocator.roles.owner, allocator.full_attn_allocator),
        *allocator.window_allocators.items(),
    ):
        ids = band.ids
        ids.reset()
        ids.bind(
            torch.tensor([1, 2, 3], dtype=torch.int64),
            torch.tensor([5, 3, 7], dtype=torch.int64),
        )
    for name, space in sorted(runner_ids._spaces.items()):
        virtual = torch.arange(page - 2, 3 * page + 2, dtype=torch.int64)
        if space.prepare_read is not None:
            space.prepare_read()
        out[name]["write"] = tuple(space.ids(virtual).tolist())
        if space.read_v2p is not None:
            out[name]["read_v2p"] = tuple(space.read_v2p[:8].tolist())
    for _, band in (
        ("owner", allocator.full_attn_allocator),
        *allocator.window_allocators.items(),
    ):
        band.ids.reset()
    return out


def _draft_band_fact(lifetime) -> tuple:
    """A draft-only band as (layer kind, window)."""
    if isinstance(lifetime, WindowLifetime):
        return ("window", lifetime.window)
    return ("state" if isinstance(lifetime, StateLifetime) else "full", None)


def fused_draft_layout_summary(bundle, placement, bindings) -> dict:
    """Plain data pinning every byte a target and its fused draft runners
    address, read off the built views (offsets from the arena's first byte,
    shapes, strides, dtypes) rather than off layout specs: the chain, each
    band, the sink, the placement, the target's routed layers, state, request
    parts (verify scratch among them), what PD and HiCache take, the unit
    layouts and their identity, and each draft runner's routed layers, state
    and id spaces."""
    arena = bundle.arena
    allocator = bundle.token_to_kv_pool_allocator
    plan = allocator.plan
    raw_base = arena.raw.data_ptr()
    out = {
        "chain": tuple((b.name, b.grow_direction) for b in arena.bands),
        "bands": _band_facts(arena),
        "sink_bytes": plan.sink_bytes(),
        "target": _router_facts(bundle.token_to_kv_pool.layer_router, raw_base),
    }
    router = bundle.token_to_kv_pool.layer_router
    parts = {}
    for part in sorted(router._part_views):
        indices = router.part_indices(part)
        if not indices:
            continue
        parts[part] = {
            layer_id: _bytes_fact(
                getattr(
                    router.layer(layer_id, part).view, "get_index_k_with_scale_buffer"
                )(router.layer(layer_id, part).view_layer_id),
                raw_base,
            )
            for layer_id in indices
        }
    if parts:
        out["target_parts"] = parts
    if allocator.state is not None:
        out["target_state"] = _state_facts(allocator.state.pool, raw_base)
    requests = {
        s.name: {
            name: _bytes_fact(view, raw_base)
            for name, view in s.spec.part_views(arena).items()
        }
        for s in plan.requests()
    }
    if requests:
        out["target_requests"] = requests
    out.update(_consumer_facts(bundle.storage, raw_base))
    out.update(_unit_layout_facts(plan))
    if placement is not None:
        out["placement"] = {
            "regions": {h: placement.parts[h].lane_num for h in placement.hosts()},
            "runners": tuple(dict(sorted(r.ranges.items())) for r in placement.runners),
            "new_bands": {
                n: _draft_band_fact(placement.parts[n].lifetime)
                for n in sorted(plan.draft_only_names())
            },
            "hosted": {
                n: "window"
                for n, part in sorted(placement.parts.items())
                if isinstance(part.lifetime, WindowLifetime)
                and n not in plan.draft_only_names()
                and n != window_sub_pool_name(None)
            },
        }
        out["fused_entry_bytes"] = {
            h: plan.sub_pool(h).layout.entry_bytes for h in placement.hosts()
        }
    drafts = []
    for binding in bindings:
        draft = {}
        pool = binding.token_to_kv_pool
        draft["kv"] = _router_facts(pool.layer_router, raw_base)
        draft["pool"] = {
            "routed": pool
            is not pool.layer_router.view(pool.layer_router.sub_pools()[0].name),
            "head_num": pool.head_num,
            "head_dim": pool.head_dim,
        }
        if binding.state is not allocator.state:
            draft["state"] = {
                "layer_map": tuple(sorted(binding.state.layer_map.items())),
                **_state_facts(binding.state.pool, raw_base),
            }
        draft["ids"] = _draft_id_facts(bundle, pool)
        drafts.append(draft)
    out["drafts"] = tuple(drafts)
    return out
