"""KV pools a DRAFT runner binds over the draft lanes fused into the target's
unified pool: same pages, same slot ids, same v2p table as the target -- one
allocation, one free, one relocation.

Each draft part binds by its geometry: KV parts (MHA or MLA rows) through
`_bind_dense`, recurrent-state parts through `_bind_state`.
"""

from typing import Any, List, Mapping, Optional, Tuple

import msgspec

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.decl import (
    INDEX_K_PART,
    MLAGeometry,
    StateGeometry,
    WindowLifetime,
)
from sglang.srt.mem_cache.kv.layout.composite import CompositeSubPoolSpec
from sglang.srt.mem_cache.kv.layout.index_key import DRAFT_INDEX_K_PART, IndexKeyView
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView
from sglang.srt.mem_cache.kv.layout.mla import DraftMLAView
from sglang.srt.mem_cache.kv.layout.state import DraftStateView, MambaSubPoolSpec
from sglang.srt.mem_cache.kv.memory.arena import KVArena
from sglang.srt.mem_cache.kv.plan import KVStoragePlan
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.layout.fused_draft import (
    FusedDraftPlacement,
    draft_state_layer_ids,
    draft_swa_layer_ids,
)

# The binder families, in the order a runner binds them.
_DENSE, _STATE = "dense", "state"


def _family(placement: FusedDraftPlacement, host: str) -> str:
    """Which binder serves the draft part ``host`` stores: its geometry decides."""
    geometry = placement.parts[host].geometry
    return _STATE if isinstance(geometry, StateGeometry) else _DENSE


def draft_kv_layer_ids(model) -> List[int]:
    """Layer ids owning attention KV in the BUILT draft model, in layer order.
    Window layers count -- a window is a parameter of the attention layer;
    linear and recurrent layers have no attention module and are absent."""
    from sglang.srt.layers.radix_attention import RadixAttention

    return sorted(
        {m.layer_id for m in model.modules() if isinstance(m, RadixAttention)}
    )


def draft_state_layer_classes(model) -> List[str]:
    """Class names of the BUILT draft model's recurrent / linear-attention
    modules. A runner the placement gives no state lanes would run any of
    these with no state pool of its own."""
    from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

    return sorted(
        {
            type(m).__name__
            for m in model.modules()
            if isinstance(m, (MambaMixer2, RadixLinearAttention))
        }
    )


class FusedDraftBinding(msgspec.Struct, frozen=True, kw_only=True):
    """What a draft runner binds: its KV pool over the fused lanes, the
    request table it reads (the target's), and the recurrent state its KV
    pool routes (the target's, until a state binder gives it its own)."""

    token_to_kv_pool: Any = None
    req_to_token_pool: Any = None
    state: Optional[StateStorage] = None


class BindContext(msgspec.Struct, frozen=True, kw_only=True):
    """One runner's inputs to every binder: the target's arena and plan, the
    name of its owner sub-pool (whose ids the batch's write locs carry), and
    its recurrent state."""

    placement: FusedDraftPlacement
    runner: int
    arena: Any  # KVArena
    plan: Any  # KVStoragePlan
    owner: str
    target_state: Optional[StateStorage]
    model: Any
    model_config: Any
    page_size: int

    def hosts_of(self, family: str) -> Tuple[str, ...]:
        """This runner's hosts of ``family`` that hold lanes for it."""
        return tuple(
            host
            for host in self.placement.hosts()
            if _family(self.placement, host) == family
            and len(self.placement.lanes_for(self.runner, host)) > 0
        )


def bind_fused_draft(
    *,
    placement: FusedDraftPlacement,
    runner: int,
    arena: KVArena,
    plan: KVStoragePlan,
    owner: str,
    target_state: Optional[StateStorage],
    model,
    model_config,
    req_to_token_pool,
    page_size: int,
) -> FusedDraftBinding:
    """Bind draft runner ``runner`` to its fused lanes: one binder per family
    of draft part that holds lanes for it, KV parts first, each refining the
    binding the previous one returned."""
    ctx = BindContext(
        placement=placement,
        runner=runner,
        arena=arena,
        plan=plan,
        owner=owner,
        target_state=target_state,
        model=model,
        model_config=model_config,
        page_size=page_size,
    )
    binders = {_DENSE: _bind_dense, _STATE: _bind_state}
    families = [family for family in binders if ctx.hosts_of(family)]
    assert families, f"draft runner {runner} holds no lane in any host"
    binding = FusedDraftBinding(req_to_token_pool=req_to_token_pool, state=target_state)
    for family in families:
        binding = binders[family](ctx, binding)
    assert binding.token_to_kv_pool is not None, (
        f"draft runner {runner}: no binder produced a KV pool"
    )
    return binding


def _bind_dense(ctx: BindContext, binding: FusedDraftBinding) -> FusedDraftBinding:
    """Bind draft model layer ids to the lanes sized from its configuration.

    Reject count mismatches to prevent aliasing. Window layers use the band
    whose retention matches their declared lifetime.
    Owner-only drafts use that view directly; other drafts route each layer to
    its host view and id space.
    """
    hosts = ctx.hosts_of(_DENSE)
    kv_layer_ids = draft_kv_layer_ids(ctx.model)
    if len(hosts) == 1:
        layers_by_host = {hosts[0]: list(kv_layer_ids)}
    else:
        # Both kinds in one runner: a replicated head, whose config lists every
        # window layer (a per-depth runner's config is clipped to its block).
        window = set(draft_swa_layer_ids(ctx.model_config))
        layers_by_host = {
            host: [
                layer_id
                for layer_id in kv_layer_ids
                if (layer_id in window)
                == isinstance(ctx.placement.parts[host].lifetime, WindowLifetime)
            ]
            for host in hosts
        }
    lanes_by_host = {host: ctx.placement.lanes_for(ctx.runner, host) for host in hosts}
    assert all(
        len(layers_by_host[host]) == len(lanes_by_host[host]) for host in hosts
    ), (
        f"draft runner {ctx.runner}: layers {layers_by_host} vs placed lanes "
        f"{ {host: list(lanes) for host, lanes in lanes_by_host.items()} }"
    )
    if hosts == (ctx.owner,) and not isinstance(
        ctx.placement.parts[ctx.owner].geometry, MLAGeometry
    ):
        pool = DraftMHAView(
            arena=ctx.arena,
            host_spec=ctx.plan.sub_pool(ctx.owner).spec,
            layer_lanes=dict(zip(layers_by_host[ctx.owner], lanes_by_host[ctx.owner])),
            page_size=ctx.page_size,
        )
        return msgspec.structs.replace(binding, token_to_kv_pool=pool)
    pool = routed_draft_pool(
        arena=ctx.arena,
        plan=ctx.plan,
        owner=ctx.owner,
        page_size=ctx.page_size,
        lanes_by_host={
            host: dict(zip(layers_by_host[host], lanes_by_host[host])) for host in hosts
        },
    )
    return msgspec.structs.replace(binding, token_to_kv_pool=pool)


def routed_draft_pool(
    *,
    arena: KVArena,
    plan: KVStoragePlan,
    owner: str,
    page_size: int,
    lanes_by_host: Mapping[str, Mapping[int, int]],
) -> RoutedKVCache:
    """A draft runner's pool over several host sub-pools (or one other than
    the owner): each host's draft view holds the runner's layers there, and
    each layer routes to its host's view by its index among them, as the
    target's pool routes its own layers. ``lanes_by_host`` maps each host, in
    plan order, to the runner's model layer ids there and their lanes."""
    layer_maps = []
    for host, layer_lanes in lanes_by_host.items():
        layer_ids = sorted(layer_lanes)
        view_type = (
            DraftMLAView
            if isinstance(plan.sub_pool(host).spec.draft_part.geometry, MLAGeometry)
            else DraftMHAView
        )
        view = view_type(
            arena=arena,
            host_spec=plan.sub_pool(host).spec,
            layer_lanes={
                idx: layer_lanes[layer_id] for idx, layer_id in enumerate(layer_ids)
            },
            page_size=page_size,
        )
        layer_maps.append(
            (host, view, {layer_id: idx for idx, layer_id in enumerate(layer_ids)})
        )
    # A backend's one window rail reads the window host playing the
    # sliding-window role: the longest, when the layers span several.
    windows = {
        host: plan.sub_pool(host).lifetime.window
        for host in lanes_by_host
        if isinstance(plan.sub_pool(host).lifetime, WindowLifetime)
    }
    roles = {}
    if windows:
        roles[IdSpaceKind.SLIDING_WINDOW] = max(
            windows,
            key=lambda host: WindowLifetime(window=windows[host]).retention(),
        )
    layer_ids = [layer_id for _, _, indices in layer_maps for layer_id in indices]
    lead = layer_maps[0][1]
    pool = RoutedKVCache(
        arena=arena,
        owner=owner,
        roles=roles,
        windows=windows,
        layer_maps=layer_maps,
        page_size=page_size,
        start_layer=min(layer_ids),
        end_layer=max(layer_ids),
        size=arena.num_entries(owner) - 1,
        head_num=lead.head_num,
        head_dim=lead.head_dim,
    )
    _bind_draft_index_keys(
        pool,
        arena=arena,
        plan=plan,
        owner=owner,
        page_size=page_size,
        layer_lanes=lanes_by_host.get(owner, {}),
    )
    return pool


def _bind_draft_index_keys(
    pool: RoutedKVCache,
    *,
    arena: KVArena,
    plan: KVStoragePlan,
    owner: str,
    page_size: int,
    layer_lanes: Mapping[int, int],
) -> None:
    """Routes a sparse-attention draft's index keys, kept by lane in the
    owner's composite unit, to the runner's layers there."""
    if not layer_lanes:
        return
    spec = plan.sub_pool(owner).spec
    part = spec.draft_part
    if (
        not isinstance(spec, CompositeSubPoolSpec)
        or part is None
        or not isinstance(part.geometry, MLAGeometry)
        or part.index_geometry is None
    ):
        return
    layer_ids = tuple(sorted(layer_lanes))
    pool.layer_router.bind_part(
        sub_pool=owner,
        part=INDEX_K_PART,
        view=IndexKeyView.in_unit(
            arena=arena,
            spec=spec,
            geometry=part.index_geometry,
            page_size=page_size,
            model_layer_ids=layer_ids,
            part_name=DRAFT_INDEX_K_PART,
            layer_index=[layer_lanes[layer_id] for layer_id in layer_ids],
        ),
        indices={layer_id: i for i, layer_id in enumerate(layer_ids)},
    )


def _runner_state_layer_ids(ctx: BindContext) -> Tuple[int, ...]:
    """The recurrent-state layer ids this runner serves: its own depth for a
    per-depth head, every state layer otherwise."""
    mc = ctx.model_config
    num_depths = mc.num_nextn_predict_layers
    num_depths = 1 if num_depths is None else int(num_depths)
    layer_ids = draft_state_layer_ids(mc, num_depths=num_depths)
    if num_depths > 1:
        return (ctx.runner,) if ctx.runner in layer_ids else ()
    return layer_ids


def fused_draft_state(
    *,
    target: StateStorage,
    arena: KVArena,
    spec: MambaSubPoolSpec,
    layer_lanes: Mapping[int, int],
) -> StateStorage:
    """A draft runner's recurrent state over the draft block fused into the
    target's state entries: the target's slots (the draft's slot ids ARE the
    target's), and a view of the block keyed by the runner's own layer ids."""
    return StateStorage(
        sub_pool=target.sub_pool,
        pool=DraftStateView(
            arena=arena,
            spec=spec,
            layer_lanes=layer_lanes,
        ),
        slots=target.slots,
        layer_map={layer_id: idx for idx, layer_id in enumerate(sorted(layer_lanes))},
        short_conv_pool=target.short_conv_pool,
        ngram_pool=target.ngram_pool,
    )


def _bind_state(ctx: BindContext, binding: FusedDraftBinding) -> FusedDraftBinding:
    """This runner's recurrent-state block, over the target's slots."""
    hosts = ctx.hosts_of(_STATE)
    assert hosts == ("mamba",), (
        f"the state binder serves the 'mamba' host alone; got {hosts}"
    )
    target = ctx.target_state
    assert target is not None, (
        "a fused draft state block needs the target's unified state pool"
    )
    layer_ids = _runner_state_layer_ids(ctx)
    lanes = ctx.placement.lanes_for(ctx.runner, "mamba")
    assert len(layer_ids) == len(lanes), (
        f"draft runner {ctx.runner}: state layers {list(layer_ids)} vs placed "
        f"lanes {list(lanes)}"
    )
    state = fused_draft_state(
        target=target,
        arena=ctx.arena,
        spec=ctx.plan.sub_pool(target.sub_pool).spec,
        layer_lanes=dict(zip(layer_ids, lanes)),
    )
    return msgspec.structs.replace(binding, state=state)
