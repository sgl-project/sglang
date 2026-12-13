"""Build the unified KV storage from declarations: plan, size, then construct.

`build_unified_pools` is the one entry point and returns a `KVStorage`. Every
plan gets one arena of bytes, a view per sub-pool, one `RoutedKVCache` over the
token views and one `ChainAllocator` over all of them.
"""

import logging
from typing import AbstractSet, Any, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.decl import (
    IndexKeyGeometry,
    KVLayerDecl,
    MHAGeometry,
    MLAGeometry,
    PartDecl,
    RequestLifetime,
    RowGeometry,
    StateLifetime,
    WindowLifetime,
    latent_rows_writer_refusal,
)
from sglang.srt.mem_cache.kv.layout.index_key import IndexKeyView
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.kv.layout.mla import LayerMajorMLAView, MLAView
from sglang.srt.mem_cache.kv.layout.state import NGramView, ShortConvView, StateView
from sglang.srt.mem_cache.kv.memory.arena import GB, KVArena, plan_bands
from sglang.srt.mem_cache.kv.plan import (
    KVStoragePlan,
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
    # A test fixture laying out bytes it writes itself, never through a
    # runtime's writers: its small arithmetic shapes (the golden's 160 B DSA
    # rows, RoPE 8) need not be ones a writer fills (`check_writers`).
    layout_only: bool = False


def _log_banner(*lines) -> None:
    rule = "[unified-memory-pool] " + "=" * 60
    logger.info(rule)
    for line in lines:
        logger.info("[unified-memory-pool] %s", line)
    logger.info(rule)


def _unit_layout_lines(plan: KVStoragePlan) -> Tuple[str, ...]:
    """Per sub-pool, its unit and where each row type sits in it; then the
    identity a PD peer's layout must match."""
    lines = []
    for sub_pool in plan.owner_first():
        layout = plan.unit_layout(sub_pool.name)
        rows = "; ".join(
            f"{'' if t.owner == 'target' else t.owner + ' '}{t.part}.{t.family} "
            f"x{len(t.layer_offsets)} at byte {t.layer_offsets[0]}: "
            f"{t.rows_per_page} per unit, stride {t.row_stride} B, "
            f"{tuple(t.row_shape)} {t.dtype}"
            for t in layout.types
        )
        unit = (
            f"{layout.page_bytes} B units of {layout.page_size} tokens"
            if layout.whole_pages
            else f"{layout.page_size} x {layout.entry_bytes} B units"
        )
        lines.append(f"  {sub_pool.name} ({layout.strategy}): {unit}; {rows}")
    return (*lines, f"  layout identity {plan.layout_identity()}")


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


def part_view(part: PartDecl, *, sub_pool: PlannedSubPool, arena: KVArena):
    """The view a token sub-pool's part is read through, by its geometry: K
    and V rows (`MHAView`), latent rows (`MLAView`, or `LayerMajorMLAView`
    for rows stored in a row format), index keys (`IndexKeyView`). Its layers
    are the part's; a fused draft's part, which its runners read through
    views of their own, gives a view of no layers."""
    geometry = part.geometry
    if isinstance(geometry, MHAGeometry):
        view = MHAView
    elif isinstance(geometry, MLAGeometry):
        view = MLAView if geometry.row_format is None else LayerMajorMLAView
    elif isinstance(geometry, IndexKeyGeometry):
        view = IndexKeyView
    else:
        raise NotImplementedError(
            f"sub-pool {sub_pool.name!r}: no view reads {type(geometry).__name__} rows"
        )
    return view(
        arena=arena,
        sub_pool=sub_pool.name,
        layout=sub_pool.layout,
        geometry=geometry,
        model_layer_ids=part.layer_ids if part.owner == "target" else (),
    )


def _bind_parts(router, plan: KVStoragePlan, arena: KVArena) -> None:
    """Routes by part name the parts the target keeps beside its KV in a
    token sub-pool, but for a part of one row family (`RowGeometry`), which
    no view reads."""
    for sub_pool in plan.sub_pools:
        for part in sub_pool.parts[1:]:
            if part.owner != "target" or isinstance(part.geometry, RowGeometry):
                continue
            router.bind_part(
                sub_pool=sub_pool.name,
                part=part.name,
                view=part_view(part, sub_pool=sub_pool, arena=arena),
                indices={layer_id: i for i, layer_id in enumerate(part.layer_ids)},
            )


def check_writers(plan: KVStoragePlan) -> None:
    """Refuse a plan whose stored rows its writers cannot fill: an executable
    plan's check, made before its arena is allocated. Planning checks what
    the views read (`latent_rows_refusal`); this checks what the writers
    write (`latent_rows_writer_refusal`)."""
    for sub_pool in plan.sub_pools:
        for part in sub_pool.parts:
            if not isinstance(part.geometry, MLAGeometry):
                continue
            reason = latent_rows_writer_refusal(part.geometry)
            if reason is not None:
                raise ValueError(
                    f"sub-pool {sub_pool.name!r}: {part.owner} part {part.name!r} "
                    f"on layers {list(part.layer_ids)}: {reason}"
                )


def build_kv_storage(
    plan: KVStoragePlan,
    sized: SizedKVStorage,
    ctx: UnifiedBuildContext,
) -> KVStorage:
    """Construct the arena, views, allocator and request storage for ``plan``,
    once its writers can fill every row it stores (`check_writers`)."""
    assert not ctx.is_draft_worker, (
        "a draft worker binds views over the target's buffer instead of "
        "building one of its own"
    )
    if not ctx.layout_only:
        check_writers(plan)
    owner = plan.owner()
    window = plan.primary_window()
    state = plan.of_lifetime(StateLifetime)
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
    views = {
        s.name: part_view(s.parts[0], sub_pool=s, arena=arena) for s in token_sub_pools
    }
    # Without a window, capacity uses the configured cap;
    # window chains use the owner's current arena slots.
    kv_size = sized.full_tokens if window is None else arena.num_entries(owner.name) - 1
    owner_kv = owner.parts[0].geometry
    owner_is_mha = isinstance(owner_kv, MHAGeometry)
    token_to_kv_pool = RoutedKVCache(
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
        head_num=owner_kv.head_num if owner_is_mha else ctx.head_num,
        head_dim=owner_kv.head_dim if owner_is_mha else ctx.head_dim,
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
    _bind_parts(token_to_kv_pool.layer_router, plan, arena)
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
            f"{s.name}({len(s.layer_ids)} layers, entry_bytes={s.layout.entry_bytes})"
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
        *_unit_layout_lines(plan),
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
    layer_major: AbstractSet[str] = frozenset(),
    parts: Sequence[PartDecl] = (),
) -> KVStorage:
    """Declarations -> plan -> sizing -> the unified KV storage."""
    plan = plan_kv_storage(
        decls,
        page_size=page_size,
        fused_draft=fused_draft,
        speculative_num_draft_tokens=ctx.speculative_num_draft_tokens,
        layer_major=layer_major,
        parts=parts,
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
