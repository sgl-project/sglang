"""Build the unified KV storage from declarations: plan, size, then construct.

`build_unified_pools` is the one entry point and returns a `KVStorage`. Every
plan gets one arena of bytes, a view per sub-pool, one `RoutedKVCache` over the
token views and one `ChainAllocator` over all of them.
"""

import logging
from typing import Any, Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.decl import (
    KV_PART,
    IndexKeyGeometry,
    KVLayerDecl,
    MHAGeometry,
    MLAGeometry,
    RequestLifetime,
    StateLifetime,
    WindowLifetime,
)
from sglang.srt.mem_cache.kv.layout.composite import (
    CompositeSubPoolSpec,
    UnitPartGeometry,
)
from sglang.srt.mem_cache.kv.layout.index_key import IndexKeyView
from sglang.srt.mem_cache.kv.layout.mha import (
    CompositeMHAView,
    MHAView,
)
from sglang.srt.mem_cache.kv.layout.mla import (
    LayerMajorMLAView,
    MLASubPoolSpec,
    MLAView,
)
from sglang.srt.mem_cache.kv.layout.state import NGramView, ShortConvView, StateView
from sglang.srt.mem_cache.kv.memory.arena import GB, KVArena, plan_bands
from sglang.srt.mem_cache.kv.plan import (
    KVStoragePlan,
    PlannedPart,
    PlannedSubPool,
    plan_kv_storage,
)
from sglang.srt.mem_cache.kv.requests import RequestTable, RowUnits, StateTracking
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.kv.sizing import (
    KVSizingInputs,
    SizedKVStorage,
    size_plan,
)
from sglang.srt.mem_cache.kv.state_policy import StateSlotStrategy
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.kv.storage import KVStorage
from sglang.srt.mem_cache.layout.fused_draft import FusedDraftPlacement
from sglang.srt.mem_cache.unified_memory_pool import (
    _wire_mamba_slot_allocator,
)

logger = logging.getLogger(__name__)


class UnifiedBuildContext(msgspec.Struct, frozen=True, kw_only=True):
    """What the constructed objects need beyond the plan and its sizing."""

    device: str
    start_layer: int
    end_layer: int
    enable_memory_saver: bool
    need_sort: bool
    lazy_compaction: bool = True
    forward_stream: Optional[Any] = None  # torch.cuda.Stream
    post_capture_active: bool = False
    is_draft_worker: bool = False
    # Per-rank model KV geometry, including when the owner stores MLA latents.
    head_num: Optional[int] = None
    head_dim: Optional[int] = None
    # Optional constructor override for models whose routed cache binds extra
    # composite unit parts or request parts.
    cache_factory: Optional[Callable[..., RoutedKVCache]] = None
    # The request table (every plan) and the state storage (a plan with state).
    max_num_reqs: int = 0
    state_cache_params: Optional[Any] = None
    enable_mamba_extra_buffer: bool = False
    enable_mamba_extra_buffer_lazy: bool = False
    speculative_num_draft_tokens: Optional[int] = None
    launches_before_result: bool = False
    decode_pre_alloc_size: int = 0
    # Logged only: the state share governs the total budget, not the split.
    mamba_full_memory_ratio: Optional[float] = None


def _log_banner(*lines) -> None:
    rule = "[unified-memory-pool] " + "=" * 60
    logger.info(rule)
    for line in lines:
        logger.info("[unified-memory-pool] %s", line)
    logger.info(rule)


def _build_request_table(
    plan: KVStoragePlan, ctx: UnifiedBuildContext, sized: SizedKVStorage
) -> RequestTable:
    """The request table: a row per running request (and per preallocated
    transfer), with the state slot columns when the plan has a state sub-pool."""
    state = plan.of_lifetime(StateLifetime)
    strategy = sized.state_strategy
    return RequestTable(
        size=sized.max_running_requests,
        reserved_rows=sized.request_rows,
        pre_alloc_size=ctx.decode_pre_alloc_size,
        row_width=sized.req_to_token_row_width,
        state_sub_pool=None if state is None else state.name,
        tracking=(
            None
            if state is None
            else StateTracking(
                extra_buffer=strategy.extra_buffer,
                lazy=strategy.lazy,
                track_slots=strategy.tracking_slots,
                initial_slots=strategy.initial_tracking_slots,
            )
        ),
        device=ctx.device,
        enable_memory_saver=ctx.enable_memory_saver,
    )


def _request_parts_of(
    plan: KVStoragePlan, arena: KVArena, owner: str
) -> dict[str, torch.Tensor]:
    """The request sub-pools' views of the parts sub-pool ``owner`` declared,
    by their names within ``owner``."""
    prefix = f"{owner}."
    return {
        name.removeprefix(prefix): view
        for sub_pool in plan.requests()
        for name, view in sub_pool.spec.part_views(arena).items()
        if name.startswith(prefix)
    }


def plan_request_parts(plan: KVStoragePlan, arena: KVArena) -> dict[str, torch.Tensor]:
    """The plan's state-owned request payloads, keyed by their local names."""
    return (
        {}
        if (state := plan.of_lifetime(StateLifetime)) is None
        else _request_parts_of(plan, arena, state.name)
    )


def _build_state_storage(
    plan: KVStoragePlan,
    arena: KVArena,
    ctx: UnifiedBuildContext,
) -> StateStorage:
    """The state sub-pool's storage, without its slots: those come from the
    chain allocator's state band (`_wire_mamba_slot_allocator`). Its verify
    scratch is request parts, addressed by request unit."""
    state = plan.of_lifetime(StateLifetime)
    layer_ids = list(state.layer_ids)
    request_parts = _request_parts_of(plan, arena, state.name)
    windows = [
        request_parts.get(f"intermediate_conv_window.{i}")
        for i in range(len(state.spec.conv_state_shapes))
    ]
    speculative = windows[0] is not None
    pool = StateView(
        arena=arena,
        spec=state.spec,
        mamba_layer_ids=layer_ids,
        enable_memory_saver=ctx.enable_memory_saver,
        request_parts=request_parts,
        intermediate_ssm=request_parts.get("intermediate_ssm"),
        intermediate_conv_window=windows if speculative else None,
    )
    return StateStorage(
        sub_pool=state.name,
        pool=pool,
        slots=None,
        layer_map={layer_id: i for i, layer_id in enumerate(layer_ids)},
        short_conv_pool=ShortConvView(state.spec.extra_parts, pool.extra_views, {}),
        ngram_pool=NGramView(state.spec.extra_parts, pool.extra_views, {}),
    )


def _build_token_view(
    sub_pool: PlannedSubPool,
    arena: KVArena,
    plan: KVStoragePlan,
    ctx: UnifiedBuildContext,
):
    """A token sub-pool's view in its layout; a composite's other parts are
    bound by `_bind_unit_parts`."""
    if isinstance(sub_pool.spec, CompositeSubPoolSpec):
        kv = sub_pool.part(KV_PART)
        return _unit_view(kv, sub_pool, arena, plan)
    if isinstance(sub_pool.spec, MLASubPoolSpec):
        # Addressed by the 0..N-1 index of its layers, so start_layer stays 0.
        return MLAView(
            arena=arena,
            spec=sub_pool.spec,
            kv_cache_dtype=sub_pool.geometry.kv_cache_dtype,
            page_size=plan.page_size,
            model_layer_ids=tuple(sub_pool.layer_ids),
        )
    return MHAView(
        arena=arena,
        spec=sub_pool.spec,
        page_size=plan.page_size,
        model_layer_ids=tuple(sub_pool.layer_ids),
        start_layer=0,
        end_layer=len(sub_pool.layer_ids) - 1,
    )


def _unit_view(
    part: PlannedPart, sub_pool: PlannedSubPool, arena: KVArena, plan: KVStoragePlan
):
    """The view a composite sub-pool's part is read through."""
    geometry = part.geometry
    if isinstance(geometry, MHAGeometry):
        return CompositeMHAView(
            arena=arena,
            spec=sub_pool.spec,
            geometry=geometry,
            page_size=plan.page_size,
            model_layer_ids=part.layer_ids,
        )
    if isinstance(geometry, UnitPartGeometry):
        return geometry.unit_view(
            arena=arena, spec=sub_pool.spec, part=part, page_size=plan.page_size
        )
    if isinstance(geometry, MLAGeometry) and geometry.layer_major:
        return LayerMajorMLAView(
            arena=arena,
            spec=sub_pool.spec,
            geometry=geometry,
            page_size=plan.page_size,
            model_layer_ids=part.layer_ids,
        )
    if isinstance(geometry, IndexKeyGeometry):
        return IndexKeyView(
            arena=arena,
            spec=sub_pool.spec,
            geometry=geometry,
            page_size=plan.page_size,
            model_layer_ids=part.layer_ids,
        )
    raise NotImplementedError(
        f"sub-pool {sub_pool.name!r}: no view reads {type(geometry).__name__} "
        "from a composite unit"
    )


def bind_unit_part(
    router,
    plan: KVStoragePlan,
    arena: KVArena,
    *,
    sub_pool: str,
    part_name: str,
    layer_ids: Optional[Sequence[int]] = None,
) -> None:
    """Bind one planned unit part, optionally routing it by another layer set."""
    planned = plan.sub_pool(sub_pool)
    part = planned.part(part_name)
    routed_layers = part.layer_ids if layer_ids is None else tuple(layer_ids)
    if len(routed_layers) != len(part.layer_ids):
        raise ValueError(
            f"part {part.name!r}: routed layer count must match planned layer count"
        )
    router.bind_part(
        sub_pool=planned.name,
        part=part.name,
        view=_unit_view(part, planned, arena, plan),
        indices={layer_id: i for i, layer_id in enumerate(routed_layers)},
    )


def _bind_unit_parts(router, plan: KVStoragePlan, arena: KVArena) -> None:
    """Routes each composite sub-pool's non-KV parts by part name."""
    for sub_pool in plan.sub_pools:
        for part in sub_pool.parts:
            if part.name == KV_PART:
                continue
            bind_unit_part(
                router,
                plan,
                arena,
                sub_pool=sub_pool.name,
                part_name=part.name,
            )


def build_kv_storage(
    plan: KVStoragePlan,
    sized: SizedKVStorage,
    ctx: UnifiedBuildContext,
) -> KVStorage:
    """Construct the arena, views, allocator and request storage for ``plan``."""
    assert not ctx.is_draft_worker, (
        "a draft worker binds views over the target's buffer instead of "
        "building one of its own"
    )
    owner = plan.owner()
    window = plan.primary_window()
    state = plan.of_lifetime(StateLifetime)
    for s in plan.sub_pools:
        expected = (
            None if plan.fused_draft is None else plan.fused_draft.parts.get(s.name)
        )
        assert s.spec.draft_part is expected, (
            f"sub-pool {s.name!r}: draft_part {s.spec.draft_part} does not "
            f"match the fused draft placement's {expected}"
        )
    arena = KVArena(
        bands=plan_bands(plan),
        total_bytes=sized.total_bytes,
        sink_bytes=plan.sink_bytes(),
        device=ctx.device,
        enable_memory_saver=ctx.enable_memory_saver,
        backed_after_capture=ctx.post_capture_active,
    )
    token_sub_pools = [
        s
        for s in plan.owner_first()
        if s is not state and not isinstance(s.lifetime, RequestLifetime)
    ]
    views = {s.name: _build_token_view(s, arena, plan, ctx) for s in token_sub_pools}
    # Without a window, capacity uses the configured cap;
    # window chains use the owner's current arena slots.
    kv_size = sized.full_tokens if window is None else arena.num_entries(owner.name) - 1
    owner_is_mha = isinstance(owner.geometry, MHAGeometry)
    cache_args = dict(
        arena=arena,
        owner=owner.name,
        layer_maps=[
            (
                s.name,
                views[s.name],
                {layer_id: i for i, layer_id in enumerate(s.layer_ids)},
            )
            for s in token_sub_pools
        ],
        page_size=plan.page_size,
        start_layer=ctx.start_layer,
        end_layer=ctx.end_layer,
        size=kv_size,
        # An MHA owner's heads; an MLA latent records the model's.
        head_num=owner.geometry.head_num if owner_is_mha else ctx.head_num,
        head_dim=owner.geometry.head_dim if owner_is_mha else ctx.head_dim,
        bs1_floor_terms=sized.bs1_floor_terms,
        # Backends ask for the sliding-window layers by their role: the
        # target's window.
        roles={} if window is None else {IdSpaceKind.SLIDING_WINDOW: window.name},
        # Routes carry each window sub-pool's attention window.
        windows={
            s.name: s.lifetime.window
            for s in token_sub_pools
            if isinstance(s.lifetime, WindowLifetime)
        },
    )
    if ctx.cache_factory is None:
        token_to_kv_pool = RoutedKVCache(**cache_args)
    else:
        token_to_kv_pool = ctx.cache_factory(
            plan=plan, request_parts=plan_request_parts(plan, arena), **cache_args
        )
    _bind_unit_parts(token_to_kv_pool.layer_router, plan, arena)
    req_to_token_pool = _build_request_table(plan, ctx, sized)
    state_storage = None
    if state is not None:
        state_storage = _build_state_storage(plan, arena, ctx)
        views[state.name] = state_storage.pool
    legacy_capacities = {}
    if window is not None and state is not None:
        legacy_capacities = {
            "full_max_total_num_tokens": sized.full_tokens,
            "swa_max_total_num_tokens": sized.window_tokens,
        }
    allocator = ChainAllocator(
        arena=arena,
        roles=ChainRoles(
            owner=owner.name,
            window=None if window is None else window.name,
            state=None if state is None else state.name,
            windows=tuple(
                s.name for s in plan.sub_pools if isinstance(s.lifetime, WindowLifetime)
            ),
            requests=tuple(s.name for s in plan.requests()),
        ),
        kvcache=token_to_kv_pool,
        views=views,
        device=ctx.device,
        page_size=plan.page_size,
        need_sort=ctx.need_sort,
        forward_stream=ctx.forward_stream,
        lazy_compaction=ctx.lazy_compaction,
        full_cap_tokens=sized.full_cap_tokens,
        request_rows=sized.request_rows,
        **legacy_capacities,
    )
    if window is None:
        # Host storage is sized from the configured token cap, not the
        # buffer's dynamic share.
        owner_view = views[owner.name]
        owner_view.host_capacity_tokens = sized.full_tokens
        owner_view.host_capacity_bytes = (
            sized.full_tokens * allocator.full_attn_allocator.entry_bytes
        )
    if state is not None:
        _wire_mamba_slot_allocator(
            mamba_end=allocator.mamba_allocator,
            take=allocator.alloc_state_slots,
            fits=allocator.state_slots_fit,
            estimate=allocator.estimated_state_slots_available,
            state=state_storage,
            device=ctx.device,
        )
        allocator.state = state_storage
    allocator.plan = plan
    if plan.requests():
        req_to_token_pool.bind_row_units(
            RowUnits(
                bind=allocator.alloc_request_rows, free=allocator.free_request_rows
            )
        )
    allocator.storage = KVStorage(
        plan=plan,
        sized=sized,
        router=token_to_kv_pool.layer_router,
        allocator=allocator,
        start_layer=ctx.start_layer,
        requests=req_to_token_pool,
    )
    _log_banner(
        "UNIFIED MEMORY POOL ENABLED -- sub-pools %s"
        % ", ".join(
            f"{s.name}({len(s.layer_ids)} layers, entry_bytes={s.spec.entry_bytes()})"
            for s in plan.owner_first()
        ),
        "  page_size=%d, total_bytes=%d (=%.2f GB), max_num_reqs=%d, "
        "joint_available=%d"
        % (
            plan.page_size,
            sized.total_bytes,
            sized.total_bytes / GB,
            ctx.max_num_reqs,
            allocator.available_size(),
        ),
        *(
            ()
            if ctx.mamba_full_memory_ratio is None or state is None
            else (
                "  mamba_full_memory_ratio=%s governs the total budget only, "
                "not the runtime split." % ctx.mamba_full_memory_ratio,
            )
        ),
    )
    return allocator.storage


def build_unified_pools(
    *,
    decls: Sequence[KVLayerDecl],
    page_size: int,
    sizing: KVSizingInputs,
    ctx: UnifiedBuildContext,
    fused_draft: Optional[FusedDraftPlacement] = None,
) -> KVStorage:
    """Declarations -> plan -> sizing -> the unified KV storage."""
    plan = plan_kv_storage(
        decls,
        page_size=page_size,
        fused_draft=fused_draft,
        speculative_num_draft_tokens=ctx.speculative_num_draft_tokens,
    )
    sizing = msgspec.structs.replace(
        sizing,
        max_running_requests=ctx.max_num_reqs,
        state_strategy=sizing.state_strategy
        or StateSlotStrategy(
            radix_cache=sizing.radix_cache,
            extra_buffer=ctx.enable_mamba_extra_buffer,
            overlap=ctx.launches_before_result,
            lazy=ctx.enable_mamba_extra_buffer_lazy,
        ),
        pre_alloc_rows=ctx.decode_pre_alloc_size,
    )
    sized = size_plan(plan, sizing)
    return build_kv_storage(plan, sized, ctx)
